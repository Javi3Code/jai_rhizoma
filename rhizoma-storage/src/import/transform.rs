//! Deterministic mapping from legacy rows to canonical [`MemoryRecord`]s.
//!
//! External exports go through the audited `memory_migration` adapter contract
//! (alias order, bounded affective coercion, canonical tag slugs, derived
//! `hashlib.blake2b` ids, one refusal class for an empty content). Legacy store
//! rows map their canonical columns directly. Every mapping is pure: no clock,
//! no randomness, no I/O, so the same source bytes always yield the same
//! records.

use std::collections::{BTreeMap, BTreeSet};

use rhizoma_domain::{
    AgentId, Contribution, KindBody, MemoryId, MemoryKind, MemoryRecord, MemoryStatus, OpKind,
    ProceduralBody, Provenance, Scope, SemanticBody, SourceRef, TemporalBody, TemporalState,
    TimeRange, Timestamp,
};
use serde_json::Value;

use super::hash::derive_id;
use super::iso8601::parse_millis;

/// External keys the audited adapter consumes; everything else rides into
/// `metadata` verbatim and sorted by key.
pub(crate) const CONSUMED_KEYS: [&str; 15] = [
    "id",
    "title",
    "name",
    "content",
    "text",
    "body",
    "source",
    "origin",
    "tags",
    "labels",
    "created_at",
    "timestamp",
    "date",
    "salience",
    "valence",
];

const CONTENT_KEYS: [&str; 3] = ["content", "text", "body"];
const TITLE_KEYS: [&str; 2] = ["title", "name"];
const SOURCE_KEYS: [&str; 2] = ["source", "origin"];
const TAG_KEYS: [&str; 2] = ["tags", "labels"];
const TIME_KEYS: [&str; 3] = ["created_at", "timestamp", "date"];

/// Provenance context of one source.
#[derive(Debug, Clone)]
pub(crate) struct SourceContext {
    /// Provenance system label (`local_store`, `engram`, ...).
    pub system: &'static str,
    /// Provenance store label (the source file name or `gaia`).
    pub store: String,
}

/// Pre-mapped canonical row input shared by every source reader.
#[derive(Debug, Clone)]
pub(crate) struct CanonicalInput {
    pub id: Option<String>,
    pub title: Option<String>,
    pub content: String,
    pub tags: Vec<String>,
    pub valid_from: Option<String>,
    pub created_at: Option<String>,
    pub updated_at: Option<String>,
    pub salience: Option<Value>,
    pub valence: Option<Value>,
    pub metadata: BTreeMap<String, Value>,
    pub status: MemoryStatus,
    pub extra_transformed: bool,
}

impl CanonicalInput {
    pub(crate) fn new(content: impl Into<String>) -> Self {
        Self {
            id: None,
            title: None,
            content: content.into(),
            tags: Vec::new(),
            valid_from: None,
            created_at: None,
            updated_at: None,
            salience: None,
            valence: None,
            metadata: BTreeMap::new(),
            status: MemoryStatus::Active,
            extra_transformed: false,
        }
    }
}

/// Raw payload of one source row before the transform stage.
#[derive(Debug, Clone)]
pub(crate) enum RawPayload {
    /// Canonical-shaped row (LocalStore, Engram, graph edge, quarantine).
    Canonical(Box<CanonicalInput>),
    /// External export record fed through the audited adapter.
    External(Value),
    /// Row that is derived data, not canonical truth.
    Skipped { reason: String },
    /// Row refused during source decoding.
    Rejected { reason: String, detail: String },
}

/// One row as read from a source, in deterministic order.
#[derive(Debug, Clone)]
pub(crate) struct RawRow {
    /// Stable key of the row inside its source.
    pub key: String,
    /// Decoded payload.
    pub payload: RawPayload,
}

/// Result of transforming one row.
#[derive(Debug)]
pub(crate) enum Outcome {
    /// A canonical record ready to be written.
    Record {
        record: Box<MemoryRecord>,
        transformed: bool,
    },
    /// A row classified as derived data (cache, audit, trace).
    Skipped { reason: String },
    /// A refused row: reason code plus detail, never aborting the run.
    Rejected { reason: String, detail: String },
}

impl Outcome {
    fn reject(reason: &str, detail: impl Into<String>) -> Self {
        Self::Rejected {
            reason: reason.to_string(),
            detail: detail.into(),
        }
    }
}

/// Transforms one raw row into a canonical record, a skip or a rejection.
pub(crate) fn transform(row: RawRow, ctx: &SourceContext) -> Outcome {
    match row.payload {
        RawPayload::Skipped { reason } => Outcome::Skipped { reason },
        RawPayload::Rejected { reason, detail } => Outcome::Rejected { reason, detail },
        RawPayload::Canonical(input) => finish(*input, &row.key, ctx),
        RawPayload::External(value) => adapt_external(&value, &row.key, ctx),
    }
}

/// Canonical tag slug shared with the audited Python `normalize_tag_slug`:
/// lowercased, every run of non-alphanumeric characters collapsed to one dash
/// and trimmed.
pub(crate) fn normalize_tag_slug(raw: &str) -> String {
    let mut slug = String::with_capacity(raw.len());
    let mut pending_dash = false;
    for character in raw.to_lowercase().chars() {
        if character.is_ascii_alphanumeric() {
            if pending_dash && !slug.is_empty() {
                slug.push('-');
            }
            pending_dash = false;
            slug.push(character);
        } else {
            pending_dash = true;
        }
    }
    slug
}

/// The audited external adapter: external vocabulary -> canonical input.
pub(crate) fn adapt_external(value: &Value, key: &str, ctx: &SourceContext) -> Outcome {
    let Some(object) = value.as_object() else {
        return Outcome::reject("not_a_mapping", "memory migration record must be a mapping");
    };

    let mut transformed = false;

    let Some((content_key, content_value)) = first_present(object, &CONTENT_KEYS) else {
        return Outcome::reject(
            "missing_content",
            "memory migration record has no content (tried content, text, body); \
             refusing to migrate it",
        );
    };
    let Some(content) = content_value.as_str() else {
        return Outcome::reject(
            "missing_content",
            "memory migration record has no content (tried content, text, body); \
             refusing to migrate it",
        );
    };
    if content.trim().is_empty() {
        return Outcome::reject(
            "missing_content",
            "memory migration record has no content (tried content, text, body); \
             refusing to migrate it",
        );
    }
    if content_key != "content" {
        transformed = true;
    }

    let id = object.get("id").and_then(json_to_id_string);
    if id.is_none() {
        transformed = true;
    }

    let (title, title_alias) = match first_present(object, &TITLE_KEYS) {
        Some((matched, value)) => (Some(json_to_string(value)), matched != "title"),
        None => (None, false),
    };
    transformed |= title_alias;

    let source_label = match first_present(object, &SOURCE_KEYS) {
        Some((matched, value)) => {
            transformed |= matched != "source";
            Some(json_to_string(value))
        }
        None => None,
    };

    let mut tags: Vec<String> = Vec::new();
    if let Some((matched, value)) = first_present(object, &TAG_KEYS) {
        transformed |= matched != "tags";
        match value {
            Value::String(single) => tags.push(single.clone()),
            Value::Array(items) => {
                for item in items {
                    if !item.is_null() {
                        tags.push(json_to_string(item));
                    }
                }
            }
            Value::Null => {}
            other => tags.push(json_to_string(other)),
        }
    }

    let valid_from = match first_present(object, &TIME_KEYS) {
        Some((matched, value)) => {
            transformed |= matched != "created_at";
            Some(json_to_string(value))
        }
        None => None,
    };

    let mut metadata: BTreeMap<String, Value> = BTreeMap::new();
    for (metadata_key, metadata_value) in object {
        if !CONSUMED_KEYS.contains(&metadata_key.as_str()) {
            metadata.insert(metadata_key.clone(), metadata_value.clone());
        }
    }
    if let Some(label) = source_label.as_deref().filter(|label| !label.is_empty()) {
        metadata.insert("source".to_string(), Value::String(label.to_string()));
    }

    let input = CanonicalInput {
        id,
        title,
        content: content.to_string(),
        tags,
        valid_from: valid_from.clone(),
        created_at: valid_from,
        updated_at: None,
        salience: object.get("salience").cloned(),
        valence: object.get("valence").cloned(),
        metadata,
        status: MemoryStatus::Active,
        extra_transformed: transformed,
    };
    finish(input, key, ctx)
}

fn first_present<'a>(
    object: &'a serde_json::Map<String, Value>,
    keys: &[&'static str],
) -> Option<(&'static str, &'a Value)> {
    for key in keys {
        let Some(value) = object.get(*key) else {
            continue;
        };
        if value.is_null() {
            continue;
        }
        if matches!(value, Value::String(text) if text.is_empty()) {
            continue;
        }
        return Some((*key, value));
    }
    None
}

fn json_to_string(value: &Value) -> String {
    match value {
        Value::String(text) => text.clone(),
        Value::Number(number) => number.to_string(),
        Value::Bool(flag) => flag.to_string(),
        Value::Null => String::new(),
        other => other.to_string(),
    }
}

fn json_to_id_string(value: &Value) -> Option<String> {
    match value {
        Value::String(text) if !text.is_empty() => Some(text.clone()),
        Value::Number(number) => Some(number.to_string()),
        Value::Bool(flag) => Some(flag.to_string()),
        _ => None,
    }
}

/// Coerces an affective value into `[low, high]`, reporting whether the input
/// had to be adjusted (the audited `_coerce_bounded` rule).
fn coerce_bounded(value: Option<&Value>, low: f64, high: f64) -> (f64, bool) {
    let Some(value) = value else {
        return (0.0, false);
    };
    match value {
        Value::Number(number) => match number.as_f64() {
            Some(parsed) if parsed.is_finite() && (low..=high).contains(&parsed) => (parsed, false),
            Some(parsed) if parsed.is_finite() => (parsed.clamp(low, high), true),
            _ => (0.0, true),
        },
        Value::Bool(_) => (0.0, true),
        Value::String(text) => match text.trim().parse::<f64>() {
            Ok(parsed) if parsed.is_finite() => {
                let coerced = parsed.clamp(low, high);
                (coerced, true)
            }
            _ => (0.0, true),
        },
        _ => (0.0, true),
    }
}

fn sanitize_concept(raw: &str, fallback: &str) -> (String, bool) {
    let filtered: String = raw
        .chars()
        .filter(|character| !character.is_control())
        .collect();
    let trimmed = filtered.trim();
    let mut concept = trimmed.to_string();
    while concept.len() > 200 {
        let mut boundary = 200;
        while !concept.is_char_boundary(boundary) {
            boundary -= 1;
        }
        concept.truncate(boundary);
    }
    if concept.is_empty() {
        let mut fallback_concept = fallback.to_string();
        while fallback_concept.len() > 200 {
            let mut boundary = 200;
            while !fallback_concept.is_char_boundary(boundary) {
                boundary -= 1;
            }
            fallback_concept.truncate(boundary);
        }
        return (fallback_concept, true);
    }
    let changed = concept != raw;
    (concept, changed)
}

pub(crate) fn truncate_token(raw: &str, max: usize) -> String {
    if raw.len() <= max {
        return raw.to_string();
    }
    let mut boundary = max;
    while boundary > 0 && !raw.is_char_boundary(boundary) {
        boundary -= 1;
    }
    raw[..boundary].to_string()
}

fn timestamp_or_epoch(millis: i64) -> Timestamp {
    Timestamp::from_millis(millis)
        .unwrap_or_else(|_| Timestamp::from_millis(0).expect("the Unix epoch is a valid timestamp"))
}

fn finish(input: CanonicalInput, key: &str, ctx: &SourceContext) -> Outcome {
    if input.content.trim().is_empty() {
        return Outcome::reject(
            "missing_content",
            "memory migration record has no content (tried content, text, body); \
             refusing to migrate it",
        );
    }

    let mut transformed = input.extra_transformed;

    let id_string = match input.id {
        Some(id) if !id.trim().is_empty() => id,
        _ => {
            transformed = true;
            derive_id(&input.content)
        }
    };
    let Ok(record_id) = MemoryId::new(id_string.clone()) else {
        return Outcome::reject(
            "invalid_id",
            format!("source id {id_string:?} is not a valid record id"),
        );
    };

    let raw_title = input
        .title
        .clone()
        .filter(|title| !title.trim().is_empty())
        .unwrap_or_else(|| id_string.clone());
    let (concept, concept_changed) = sanitize_concept(&raw_title, &id_string);
    transformed |= concept_changed && raw_title.trim() != concept;

    let mut tags: BTreeSet<String> = BTreeSet::new();
    for raw_tag in &input.tags {
        let slug = normalize_tag_slug(raw_tag);
        if slug.is_empty() {
            transformed = true;
            continue;
        }
        if &slug != raw_tag {
            transformed = true;
        }
        tags.insert(slug);
    }

    let (importance, salience_changed) = coerce_bounded(input.salience.as_ref(), 0.0, 1.0);
    transformed |= salience_changed;
    let (valence, valence_changed) = coerce_bounded(input.valence.as_ref(), -1.0, 1.0);
    transformed |= valence_changed;

    let created_ms = match input.created_at.as_deref() {
        Some(raw) if !raw.trim().is_empty() => match parse_millis(raw) {
            Some(millis) => millis,
            None => {
                transformed = true;
                0
            }
        },
        _ => 0,
    };
    let updated_ms = match input.updated_at.as_deref() {
        Some(raw) if !raw.trim().is_empty() => match parse_millis(raw) {
            Some(millis) => millis.max(created_ms),
            None => {
                transformed = true;
                created_ms
            }
        },
        _ => created_ms,
    };
    let valid_from_ts = match input.valid_from.as_deref() {
        Some(raw) if !raw.trim().is_empty() => match parse_millis(raw) {
            Some(millis) => Some(timestamp_or_epoch(millis)),
            None => {
                transformed = true;
                None
            }
        },
        _ => None,
    };

    let created = timestamp_or_epoch(created_ms);
    let updated = timestamp_or_epoch(updated_ms);

    let mut metadata: BTreeMap<String, Value> = input.metadata;
    if raw_title != concept {
        metadata.insert("imported_title".to_string(), Value::String(raw_title));
    }
    let valence_value = serde_json::Number::from_f64(valence)
        .map(Value::Number)
        .unwrap_or(Value::Null);
    metadata.insert("valence".to_string(), valence_value);

    let hint = metadata
        .get("kind")
        .or_else(|| metadata.get("memory_kind"))
        .and_then(|value| value.as_str())
        .map(|value| value.to_string());

    let domain = metadata
        .get("domain")
        .and_then(|value| value.as_str())
        .map(|value| value.to_string());

    let (kind, body) = match hint.as_deref() {
        Some("procedural") => {
            transformed = true;
            let steps: Vec<String> = input
                .content
                .lines()
                .map(|line| line.trim().to_string())
                .filter(|line| !line.is_empty())
                .collect();
            let steps = if steps.is_empty() {
                vec![input.content.clone()]
            } else {
                steps
            };
            match ProceduralBody::new(steps, Vec::new(), None) {
                Ok(procedural) => (MemoryKind::Procedural, KindBody::Procedural(procedural)),
                Err(error) => {
                    return Outcome::reject("invalid_record", error.to_string());
                }
            }
        }
        Some("temporal") => {
            transformed = true;
            let states = vec![TemporalState::new(
                input.content.clone(),
                valid_from_ts,
                None,
            )];
            match TemporalBody::new(states) {
                Ok(temporal) => (MemoryKind::Temporal, KindBody::Temporal(temporal)),
                Err(error) => {
                    return Outcome::reject("invalid_record", error.to_string());
                }
            }
        }
        _ => {
            let semantic = match SemanticBody::new(concept.clone(), input.content.clone(), domain) {
                Ok(semantic) => semantic,
                Err(error) => return Outcome::reject("invalid_record", error.to_string()),
            };
            (MemoryKind::Semantic, KindBody::Semantic(semantic))
        }
    };

    let Ok(store_label) = SourceRef::new(
        ctx.system,
        Some(truncate_token(&ctx.store, 200)),
        Some(truncate_token(key, 200)),
    ) else {
        return Outcome::reject("invalid_source", "source reference is not a valid token");
    };
    let Ok(owner) = AgentId::new("importer") else {
        return Outcome::reject("invalid_record", "importer agent id is not valid");
    };
    let provenance = Provenance::new(store_label.clone()).with_contribution(Contribution::new(
        owner.clone(),
        created,
        OpKind::Import,
        Some(store_label.clone()),
    ));

    let metadata_map: serde_json::Map<String, Value> = metadata.into_iter().collect();

    let built = MemoryRecord::new(
        record_id,
        input.content.clone(),
        kind,
        body,
        Scope::Global,
        owner,
        store_label,
        created,
    );
    let mut record = match built {
        Ok(record) => record,
        Err(error) => return Outcome::reject("invalid_record", error.to_string()),
    };
    record.provenance = provenance;
    record.updated_at = updated;
    record.importance = importance;
    record.tags = tags;
    record.metadata = metadata_map;
    record.status = input.status;
    if let Some(valid_from) = valid_from_ts {
        record.bi_temporal = record
            .bi_temporal
            .with_event_time(TimeRange::point(valid_from));
    }
    if let Err(error) = record.validate() {
        return Outcome::reject("invalid_record", error.to_string());
    }
    Outcome::Record {
        record: Box::new(record),
        transformed,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tag_slug_matches_the_audited_python_rule() {
        assert_eq!(normalize_tag_slug("Deploy Ops"), "deploy-ops");
        assert_eq!(normalize_tag_slug("#Ops"), "ops");
        assert_eq!(normalize_tag_slug("  A__B  "), "a-b");
        assert_eq!(normalize_tag_slug("!!!"), "");
    }

    #[test]
    fn coerce_bounded_clamps_and_rejects_non_finite_values() {
        assert_eq!(
            coerce_bounded(Some(&Value::from(0.5)), 0.0, 1.0),
            (0.5, false)
        );
        assert_eq!(coerce_bounded(Some(&Value::from(5)), 0.0, 1.0), (1.0, true));
        assert_eq!(
            coerce_bounded(Some(&Value::from("0.5")), 0.0, 1.0),
            (0.5, true)
        );
        assert_eq!(
            coerce_bounded(Some(&Value::Bool(true)), 0.0, 1.0),
            (0.0, true)
        );
        assert_eq!(
            coerce_bounded(Some(&Value::from("nope")), 0.0, 1.0),
            (0.0, true)
        );
        assert_eq!(coerce_bounded(None, -1.0, 1.0), (0.0, false));
    }
}
