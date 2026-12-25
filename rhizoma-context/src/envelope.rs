//! A2A portable memory envelope: export, parse, inspect, serialize, merge,
//! migrated from the audited `src/rhizoma/memory/memory_envelope.py`.
//!
//! Records travel between agents and processes as one versioned, validated
//! document, and the receiver decides — loudly — what to do with it.
//!
//! What an envelope is and is not, stated loudly:
//!
//! - **a portable transport format, not authentication.** The agent, the
//!   creation instant and the scope are metadata the sender asserts; the
//!   envelope cannot verify them and carries no identity proof. The receiver
//!   applies its own [`ScopeGuard`] — [`merge_envelopes`] refuses a **scope
//!   crossing**: an incoming record whose scope the receiving agent may not
//!   write, or a `private` envelope header scope asserted by another agent;
//! - **no network, no signing, no encryption.** Transport, tamper-evidence and
//!   confidentiality are out of scope;
//! - **validation-first.** Every refusal is a loud [`ContextError::InvalidEnvelope`]
//!   and nothing is ever dropped: unknown record and relation keys pass through
//!   untouched and inputs are never mutated.
//!
//! Validation resolution order (preserved from the audited contract): envelope
//! header first, then record ids (a duplicate id is reported before any field
//! defect), then relation ids, then the relations (so an edge defect is reported
//! as an edge defect), then the record fields. Pinned policies: relation
//! endpoints must reference record ids exported in the same envelope, the
//! instant is required, and self-loops are refused.
//!
//! Merge rules ([`merge_envelopes`], append-only and idempotent): identical ->
//! already-present; same id with different content -> conflict (the local record
//! is kept and the incoming document is preserved verbatim in the report, never
//! dropped and never silently applied); new id -> added. Both inputs are
//! re-validated at the boundary. Merging an envelope with itself is idempotent.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

use rhizoma_domain::{AgentId, MemoryId, Provenance, RelationKind, Scope, ScopeAction, Timestamp};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

use crate::error::{ContextError, ContextResult};
use crate::iso8601::parse_millis;
use crate::scope_guard::ScopeGuard;

/// The envelope document version. An unknown version is refused loudly; it is
/// never guessed, migrated or silently read as this shape.
pub const ENVELOPE_VERSION: u32 = 1;

/// The closed scope `kind` vocabulary of the audited candidate store.
pub const SOURCE_KINDS: [&str; 7] = [
    "personal",
    "project",
    "technical",
    "documentation",
    "conversation",
    "agent",
    "external",
];

/// The closed scope `visibility` vocabulary of the audited candidate store.
pub const VISIBILITY_LEVELS: [&str; 3] = ["private", "shared", "public"];

/// The default relation weight.
pub const DEFAULT_WEIGHT: f64 = 0.5;

const RECORD_KEYS: [&str; 11] = [
    "id",
    "title",
    "content",
    "source",
    "tags",
    "valid_from",
    "invalid_at",
    "salience",
    "valence",
    "scope",
    "provenance",
];

const RELATION_KEYS: [&str; 7] = [
    "id",
    "from",
    "to",
    "kind",
    "weight",
    "valid_from",
    "invalid_at",
];

/// The envelope header scope metadata payload: the audited closed `kind` and
/// `visibility` vocabularies plus any other field passed through untouched.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Default)]
pub struct EnvelopeScope {
    /// Closed scope kind, when stated.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kind: Option<String>,
    /// Closed visibility level, when stated.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub visibility: Option<String>,
    /// Every other scope field travels untouched.
    #[serde(flatten)]
    pub extra: Map<String, Value>,
}

impl EnvelopeScope {
    /// Sets the closed scope kind.
    #[must_use]
    pub fn with_kind(mut self, kind: impl Into<String>) -> Self {
        self.kind = Some(kind.into());
        self
    }

    /// Sets the closed visibility level.
    #[must_use]
    pub fn with_visibility(mut self, visibility: impl Into<String>) -> Self {
        self.visibility = Some(visibility.into());
        self
    }

    /// Adds a pass-through scope field.
    #[must_use]
    pub fn with_extra(mut self, key: impl Into<String>, value: Value) -> Self {
        self.extra.insert(key.into(), value);
        self
    }

    /// Validates the two closed vocabularies; other fields travel untouched.
    ///
    /// # Errors
    ///
    /// Returns [`ContextError::InvalidEnvelope`] naming an unknown `kind` or
    /// `visibility`.
    pub fn validate(&self) -> ContextResult<()> {
        if let Some(kind) = &self.kind {
            let text = kind.trim();
            if !text.is_empty() && !SOURCE_KINDS.contains(&text) {
                return Err(ContextError::InvalidEnvelope(format!(
                    "unknown scope kind {text:?}; expected one of {}",
                    list_vocabulary(&SOURCE_KINDS)
                )));
            }
        }
        if let Some(visibility) = &self.visibility {
            let text = visibility.trim();
            if !text.is_empty() && !VISIBILITY_LEVELS.contains(&text) {
                return Err(ContextError::InvalidEnvelope(format!(
                    "unknown scope visibility {text:?}; expected one of {}",
                    list_vocabulary(&VISIBILITY_LEVELS)
                )));
            }
        }
        Ok(())
    }
}

/// The sender-asserted envelope header.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EnvelopeHeader {
    /// The sending agent.
    pub agent: AgentId,
    /// When the envelope was created (required; an invented instant would be a
    /// lie and the envelope is a deterministic artifact).
    pub created_at: Timestamp,
    /// Optional header scope metadata.
    pub scope: Option<EnvelopeScope>,
}

impl EnvelopeHeader {
    /// Builds a header without scope metadata.
    #[must_use]
    pub fn new(agent: AgentId, created_at: Timestamp) -> Self {
        Self {
            agent,
            created_at,
            scope: None,
        }
    }

    /// Attaches header scope metadata.
    #[must_use]
    pub fn with_scope(mut self, scope: EnvelopeScope) -> Self {
        self.scope = Some(scope);
        self
    }
}

/// One record of an envelope.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EnvelopeRecord {
    /// Stable record identifier.
    pub id: MemoryId,
    /// Short title.
    pub title: String,
    /// Canonical text content.
    pub content: String,
    /// Provenance source name (default empty).
    #[serde(default)]
    pub source: String,
    /// Tags (default empty).
    #[serde(default)]
    pub tags: Vec<String>,
    /// Salience within `[0, 1]` (default `0.0`).
    #[serde(default)]
    pub salience: f64,
    /// Valence within `[-1, 1]` (default `0.0`).
    #[serde(default)]
    pub valence: f64,
    /// Start of the validity window; absent means an open window.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub valid_from: Option<Timestamp>,
    /// End of the validity window; absent means an open window.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub invalid_at: Option<Timestamp>,
    /// The record's domain scope, when the sender states it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub scope: Option<Scope>,
    /// Free-form provenance references, preserved verbatim.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub provenance: Option<Provenance>,
    /// Unknown keys pass through untouched.
    #[serde(flatten)]
    pub extra: Map<String, Value>,
}

impl EnvelopeRecord {
    /// A minimal record: empty source, no tags, neutral salience and valence,
    /// open validity window, no scope and no provenance.
    #[must_use]
    pub fn new(id: MemoryId, title: impl Into<String>, content: impl Into<String>) -> Self {
        Self {
            id,
            title: title.into(),
            content: content.into(),
            source: String::new(),
            tags: Vec::new(),
            salience: 0.0,
            valence: 0.0,
            valid_from: None,
            invalid_at: None,
            scope: None,
            provenance: None,
            extra: Map::new(),
        }
    }

    /// Sets the provenance source name.
    #[must_use]
    pub fn with_source(mut self, source: impl Into<String>) -> Self {
        self.source = source.into();
        self
    }

    /// Sets the tags.
    #[must_use]
    pub fn with_tags(mut self, tags: Vec<String>) -> Self {
        self.tags = tags;
        self
    }

    /// Sets the salience.
    #[must_use]
    pub fn with_salience(mut self, salience: f64) -> Self {
        self.salience = salience;
        self
    }

    /// Sets the valence.
    #[must_use]
    pub fn with_valence(mut self, valence: f64) -> Self {
        self.valence = valence;
        self
    }

    /// Sets the validity window.
    #[must_use]
    pub fn with_validity(
        mut self,
        valid_from: Option<Timestamp>,
        invalid_at: Option<Timestamp>,
    ) -> Self {
        self.valid_from = valid_from;
        self.invalid_at = invalid_at;
        self
    }

    /// Sets the domain scope.
    #[must_use]
    pub fn with_scope(mut self, scope: Scope) -> Self {
        self.scope = Some(scope);
        self
    }

    /// Sets the provenance.
    #[must_use]
    pub fn with_provenance(mut self, provenance: Provenance) -> Self {
        self.provenance = Some(provenance);
        self
    }

    /// Adds a pass-through record field.
    #[must_use]
    pub fn with_extra(mut self, key: impl Into<String>, value: impl Into<Value>) -> Self {
        self.extra.insert(key.into(), value.into());
        self
    }

    /// Validates the record's numeric ranges and its scope.
    ///
    /// # Errors
    ///
    /// Returns [`ContextError::InvalidEnvelope`] naming the field and range.
    pub fn validate(&self) -> ContextResult<()> {
        let subject = format!("record {}", self.id);
        validate_score(&subject, "salience", self.salience, 0.0, 1.0)?;
        validate_score(&subject, "valence", self.valence, -1.0, 1.0)?;
        if let Some(scope) = &self.scope {
            scope.validate().map_err(|error| {
                ContextError::InvalidEnvelope(format!("{subject}: malformed scope: {error}"))
            })?;
        }
        Ok(())
    }
}

/// One relation of an envelope.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EnvelopeRelation {
    /// The effective relation id: explicit, or derived as
    /// `rel:<from>-><to>:<kind>`.
    pub id: String,
    /// Source record id.
    pub from: MemoryId,
    /// Target record id.
    pub to: MemoryId,
    /// Closed relation kind.
    pub kind: RelationKind,
    /// Weight within `[0, 1]` (default `0.5`).
    #[serde(default = "default_weight")]
    pub weight: f64,
    /// Start of the validity window.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub valid_from: Option<Timestamp>,
    /// End of the validity window.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub invalid_at: Option<Timestamp>,
    /// Unknown keys pass through untouched.
    #[serde(flatten)]
    pub extra: Map<String, Value>,
}

fn default_weight() -> f64 {
    DEFAULT_WEIGHT
}

/// The audited derived relation id convention: `rel:<src>-><dst>:<kind>`.
#[must_use]
pub fn derived_relation_id(from: &MemoryId, to: &MemoryId, kind: RelationKind) -> String {
    format!("rel:{from}->{to}:{}", kind.as_str())
}

impl EnvelopeRelation {
    /// A relation with the derived id, the default weight and an open validity
    /// window.
    #[must_use]
    pub fn new(from: MemoryId, to: MemoryId, kind: RelationKind) -> Self {
        let id = derived_relation_id(&from, &to, kind);
        Self {
            id,
            from,
            to,
            kind,
            weight: DEFAULT_WEIGHT,
            valid_from: None,
            invalid_at: None,
            extra: Map::new(),
        }
    }

    /// Sets an explicit relation id.
    #[must_use]
    pub fn with_id(mut self, id: impl Into<String>) -> Self {
        self.id = id.into();
        self
    }

    /// Sets the weight.
    #[must_use]
    pub fn with_weight(mut self, weight: f64) -> Self {
        self.weight = weight;
        self
    }

    /// Sets the validity window.
    #[must_use]
    pub fn with_validity(
        mut self,
        valid_from: Option<Timestamp>,
        invalid_at: Option<Timestamp>,
    ) -> Self {
        self.valid_from = valid_from;
        self.invalid_at = invalid_at;
        self
    }

    /// Adds a pass-through relation field.
    #[must_use]
    pub fn with_extra(mut self, key: impl Into<String>, value: impl Into<Value>) -> Self {
        self.extra.insert(key.into(), value.into());
        self
    }
}

/// One validated envelope document.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Envelope {
    /// The document version ([`ENVELOPE_VERSION`]).
    pub envelope_version: u32,
    /// The sending agent.
    pub agent: AgentId,
    /// When the envelope was created.
    pub created_at: Timestamp,
    /// Optional header scope metadata.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub scope: Option<EnvelopeScope>,
    /// Records, in canonical order (by id).
    pub records: Vec<EnvelopeRecord>,
    /// Relations, in canonical order (by effective id).
    pub relations: Vec<EnvelopeRelation>,
}

/// The kind of one merge conflict.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ConflictKind {
    /// A record conflict.
    Record,
    /// A relation conflict.
    Relation,
}

/// One merge conflict: the incoming document, preserved verbatim.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ConflictEntry {
    /// Whether the conflict is on a record or a relation.
    pub kind: ConflictKind,
    /// The effective id the conflict happened on.
    pub id: String,
    /// The incoming document exactly as it arrived.
    pub incoming: Value,
}

/// What one merge decided, as deterministic data.
#[derive(Debug, Clone, PartialEq)]
pub struct MergeReport {
    /// Records added by the merge.
    pub added_records: usize,
    /// Records already present (identical).
    pub already_present_records: usize,
    /// Records that conflicted (same id, different content).
    pub conflicting_records: usize,
    /// Relations added by the merge.
    pub added_relations: usize,
    /// Relations already present (identical).
    pub already_present_relations: usize,
    /// Relations that conflicted (same id, different tuple).
    pub conflicting_relations: usize,
    /// Every conflict entry, sorted by kind then id.
    pub conflicts: Vec<ConflictEntry>,
    /// The merged record set, sorted by id, no duplicate ids.
    pub records: Vec<EnvelopeRecord>,
    /// The merged relation set, sorted by id, no duplicate ids.
    pub relations: Vec<EnvelopeRelation>,
}

/// A read-only summary of one validated envelope.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EnvelopeInspection {
    /// The document version.
    pub envelope_version: u32,
    /// The sending agent.
    pub agent: AgentId,
    /// When the envelope was created.
    pub created_at: Timestamp,
    /// The header scope metadata, when stated.
    pub scope: Option<EnvelopeScope>,
    /// How many records the envelope carries.
    pub record_count: usize,
    /// How many relations the envelope carries.
    pub relation_count: usize,
    /// How many records carry provenance.
    pub records_with_provenance: usize,
    /// How many records carry each scope label (`private`, `shared`, `global`,
    /// `unscoped`).
    pub scopes: BTreeMap<String, usize>,
}

fn list_vocabulary(vocabulary: &[&str]) -> String {
    vocabulary
        .iter()
        .map(|name| format!("{name:?}"))
        .collect::<Vec<_>>()
        .join(", ")
}

// ---------------------------------------------------------------------------
// Public surface
// ---------------------------------------------------------------------------

/// Maps records and relations into the versioned envelope document.
///
/// Validation runs in the audited resolution order and the result is ordered
/// deterministically (records by id, relations by effective id), independent of
/// the input permutation.
///
/// # Errors
///
/// Returns [`ContextError::InvalidEnvelope`] on any invalid input.
pub fn export_envelope(
    records: Vec<EnvelopeRecord>,
    relations: Vec<EnvelopeRelation>,
    header: EnvelopeHeader,
) -> ContextResult<Envelope> {
    assemble(header, records, relations)
}

/// Validates one envelope document into an [`Envelope`].
///
/// Runs the same validation as [`export_envelope`] on the document's own
/// records and relations, so a document that parses is a document that would
/// export. Every defect is a loud [`ContextError::InvalidEnvelope`].
///
/// # Errors
///
/// Returns [`ContextError::InvalidEnvelope`] naming the first defect in the
/// audited resolution order.
pub fn parse_envelope(document: &Value) -> ContextResult<Envelope> {
    let Some(object) = document.as_object() else {
        return Err(ContextError::InvalidEnvelope(format!(
            "envelope document must be a JSON object, got {}",
            json_type_name(document)
        )));
    };

    match object.get("envelope_version") {
        None | Some(Value::Null) => {
            return Err(ContextError::InvalidEnvelope(
                "envelope: envelope_version missing; this build reads version 1".to_string(),
            ));
        }
        Some(version) => {
            if version.as_u64() != Some(u64::from(ENVELOPE_VERSION)) {
                return Err(ContextError::InvalidEnvelope(format!(
                    "envelope: envelope_version {version} unsupported; this build reads version {ENVELOPE_VERSION}"
                )));
            }
        }
    }

    let agent = match object.get("agent") {
        Some(Value::String(text)) => {
            if text.trim().is_empty() {
                return Err(ContextError::InvalidEnvelope(
                    "envelope: agent must not be empty".to_string(),
                ));
            }
            AgentId::new(text.clone())?
        }
        other => {
            return Err(ContextError::InvalidEnvelope(format!(
                "envelope: agent must be a non-empty string, got {}",
                json_repr(other)
            )));
        }
    };
    let created_at = match object.get("created_at") {
        None | Some(Value::Null) => {
            return Err(ContextError::InvalidEnvelope(
                "envelope: created_at is required".to_string(),
            ));
        }
        Some(value) => parse_instant("envelope", "created_at", value)?,
    };
    let scope = match object.get("scope") {
        None | Some(Value::Null) => None,
        Some(Value::Object(map)) => {
            let scope = parse_scope_map(map);
            scope.validate()?;
            Some(scope)
        }
        Some(other) => {
            return Err(ContextError::InvalidEnvelope(format!(
                "envelope: scope must be a mapping, got {}",
                json_type_name(other)
            )));
        }
    };

    let records_array = match object.get("records") {
        None | Some(Value::Null) => {
            return Err(ContextError::InvalidEnvelope(
                "envelope: records section missing".to_string(),
            ));
        }
        Some(Value::Array(items)) => items,
        Some(other) => {
            return Err(ContextError::InvalidEnvelope(format!(
                "envelope: records must be an array, got {}",
                json_type_name(other)
            )));
        }
    };
    let relations_array = match object.get("relations") {
        None | Some(Value::Null) => {
            return Err(ContextError::InvalidEnvelope(
                "envelope: relations section missing".to_string(),
            ));
        }
        Some(Value::Array(items)) => items,
        Some(other) => {
            return Err(ContextError::InvalidEnvelope(format!(
                "envelope: relations must be an array, got {}",
                json_type_name(other)
            )));
        }
    };

    // First pass: record ids, before any field check, so a duplicate is
    // reported as a duplicate even when the records carry other defects.
    let mut record_ids: BTreeSet<MemoryId> = BTreeSet::new();
    for (position, value) in records_array.iter().enumerate() {
        let Some(object) = value.as_object() else {
            return Err(ContextError::InvalidEnvelope(format!(
                "record at position {position} must be a JSON object, got {}",
                json_type_name(value)
            )));
        };
        let id = parse_record_id(object.get("id"))?;
        if !record_ids.insert(id.clone()) {
            return Err(ContextError::InvalidEnvelope(format!(
                "duplicate record id {id}"
            )));
        }
    }

    // Second pass: relation ids (explicit or derived).
    let mut relation_ids: BTreeSet<String> = BTreeSet::new();
    for (position, value) in relations_array.iter().enumerate() {
        let Some(object) = value.as_object() else {
            return Err(ContextError::InvalidEnvelope(format!(
                "relation at position {position} must be a JSON object, got {}",
                json_type_name(value)
            )));
        };
        let relation_id = parse_relation_id(object)?;
        if !relation_ids.insert(relation_id.clone()) {
            return Err(ContextError::InvalidEnvelope(format!(
                "duplicate relation id {relation_id}"
            )));
        }
    }

    // Third pass: the relations, before the record fields, so a relation
    // defect is reported as a relation defect.
    let mut relations: Vec<EnvelopeRelation> = Vec::new();
    for value in relations_array {
        let object = value.as_object().expect("checked object");
        relations.push(parse_relation(object, &record_ids)?);
    }

    // Fourth pass: the records.
    let mut records: Vec<EnvelopeRecord> = Vec::new();
    for value in records_array {
        let object = value.as_object().expect("checked object");
        records.push(parse_record(object)?);
    }

    assemble(
        EnvelopeHeader {
            agent,
            created_at,
            scope,
        },
        records,
        relations,
    )
}

/// The envelope as stable pretty JSON text (trailing newline).
///
/// The envelope is re-validated first, so a rejected envelope serializes to
/// nothing at all. Two identical envelopes produce identical bytes.
///
/// # Errors
///
/// Returns [`ContextError::InvalidEnvelope`] when the envelope is invalid.
pub fn envelope_to_json(envelope: &Envelope) -> ContextResult<String> {
    let validated = revalidate(envelope)?;
    let mut text = serde_json::to_string_pretty(&validated).map_err(|error| {
        ContextError::InvalidEnvelope(format!("envelope serialization failed: {error}"))
    })?;
    text.push('\n');
    Ok(text)
}

/// Validates, then writes the envelope atomically through a `.tmp` sibling and
/// an atomic rename; returns the target path.
///
/// Validation runs before anything is created, so a rejected envelope leaves no
/// file and no temp file behind.
///
/// # Errors
///
/// Returns [`ContextError::InvalidEnvelope`] when the envelope is invalid and
/// [`ContextError::Io`] on a filesystem failure.
pub fn write_envelope(path: &Path, envelope: &Envelope) -> ContextResult<PathBuf> {
    let text = envelope_to_json(envelope)?;
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent).map_err(|error| ContextError::Io {
                path: parent.display().to_string(),
                reason: error.to_string(),
            })?;
        }
    }
    let file_name = path
        .file_name()
        .and_then(|name| name.to_str())
        .ok_or_else(|| ContextError::Io {
            path: path.display().to_string(),
            reason: "path has no usable file name".to_string(),
        })?;
    let temp = path.with_file_name(format!("{file_name}.tmp"));
    std::fs::write(&temp, text).map_err(|error| ContextError::Io {
        path: temp.display().to_string(),
        reason: error.to_string(),
    })?;
    std::fs::rename(&temp, path).map_err(|error| ContextError::Io {
        path: path.display().to_string(),
        reason: error.to_string(),
    })?;
    Ok(path.to_path_buf())
}

/// Append-only, idempotent merge of two envelopes, guarded by the receiver's
/// scope guard.
///
/// Both inputs are re-validated first. An incoming scope crossing (a record
/// whose scope the receiving agent may not write, or a `private` envelope
/// header scope asserted by another agent) refuses the whole merge; so does a
/// dangling relation endpoint. Otherwise records and relations merge by id:
/// identical -> already-present; same id, different content -> conflict (the
/// local one is kept, the incoming one preserved in the report); new id ->
/// added.
///
/// # Errors
///
/// Returns [`ContextError::ScopeViolation`] on a scope crossing,
/// [`ContextError::InvalidEnvelope`] on an invalid envelope or a dangling
/// endpoint.
pub fn merge_envelopes(
    local: &Envelope,
    incoming: &Envelope,
    guard: &ScopeGuard,
) -> ContextResult<MergeReport> {
    let local = revalidate(local)?;
    let incoming = revalidate(incoming)?;
    check_scope_crossing(&incoming, guard)?;

    let local_records: BTreeMap<MemoryId, EnvelopeRecord> = local
        .records
        .iter()
        .map(|record| (record.id.clone(), record.clone()))
        .collect();
    let local_relations: BTreeMap<String, EnvelopeRelation> = local
        .relations
        .iter()
        .map(|relation| (relation.id.clone(), relation.clone()))
        .collect();

    let mut added_records: BTreeMap<MemoryId, EnvelopeRecord> = BTreeMap::new();
    let mut already_present_records = 0usize;
    let mut conflicting_records: Vec<ConflictEntry> = Vec::new();
    for record in &incoming.records {
        match local_records.get(&record.id) {
            Some(existing) if existing == record => already_present_records += 1,
            Some(_) => conflicting_records.push(ConflictEntry {
                kind: ConflictKind::Record,
                id: record.id.to_string(),
                incoming: record_value(record)?,
            }),
            None => {
                added_records.insert(record.id.clone(), record.clone());
            }
        }
    }

    let mut merged_ids: BTreeSet<MemoryId> = local_records.keys().cloned().collect();
    merged_ids.extend(added_records.keys().cloned());

    let mut added_relations: BTreeMap<String, EnvelopeRelation> = BTreeMap::new();
    let mut already_present_relations = 0usize;
    let mut conflicting_relations: Vec<ConflictEntry> = Vec::new();
    for relation in &incoming.relations {
        for endpoint in [&relation.from, &relation.to] {
            if !merged_ids.contains(endpoint) {
                return Err(ContextError::InvalidEnvelope(format!(
                    "relation {}: unknown endpoint {endpoint}",
                    relation.id
                )));
            }
        }
        match local_relations.get(&relation.id) {
            Some(existing) if existing == relation => already_present_relations += 1,
            Some(_) => conflicting_relations.push(ConflictEntry {
                kind: ConflictKind::Relation,
                id: relation.id.clone(),
                incoming: relation_value(relation)?,
            }),
            None => {
                added_relations.insert(relation.id.clone(), relation.clone());
            }
        }
    }

    let added_records_count = added_records.len();
    let added_relations_count = added_relations.len();
    let conflicting_records_count = conflicting_records.len();
    let conflicting_relations_count = conflicting_relations.len();

    let mut conflicts = conflicting_records;
    conflicts.extend(conflicting_relations);
    conflicts.sort_by(|left, right| {
        left.kind
            .cmp(&right.kind)
            .then_with(|| left.id.cmp(&right.id))
    });

    let mut records: Vec<EnvelopeRecord> = local_records.into_values().collect();
    records.extend(added_records.into_values());
    records.sort_by(|left, right| left.id.cmp(&right.id));

    let mut relations: Vec<EnvelopeRelation> = local_relations.into_values().collect();
    relations.extend(added_relations.into_values());
    relations.sort_by(|left, right| left.id.cmp(&right.id));

    Ok(MergeReport {
        added_records: added_records_count,
        already_present_records,
        conflicting_records: conflicting_records_count,
        added_relations: added_relations_count,
        already_present_relations,
        conflicting_relations: conflicting_relations_count,
        conflicts,
        records,
        relations,
    })
}

/// A read-only inspection summary of one validated envelope.
///
/// # Errors
///
/// Returns [`ContextError::InvalidEnvelope`] when the envelope is invalid.
pub fn inspect_envelope(envelope: &Envelope) -> ContextResult<EnvelopeInspection> {
    let validated = revalidate(envelope)?;
    let mut scopes: BTreeMap<String, usize> = BTreeMap::new();
    let mut records_with_provenance = 0usize;
    for record in &validated.records {
        let label = match &record.scope {
            None => "unscoped",
            Some(Scope::Private(_)) => "private",
            Some(Scope::Shared(_)) => "shared",
            Some(Scope::Global) => "global",
        };
        *scopes.entry(label.to_string()).or_insert(0) += 1;
        if record.provenance.is_some() {
            records_with_provenance += 1;
        }
    }
    Ok(EnvelopeInspection {
        envelope_version: validated.envelope_version,
        agent: validated.agent,
        created_at: validated.created_at,
        scope: validated.scope,
        record_count: validated.records.len(),
        relation_count: validated.relations.len(),
        records_with_provenance,
        scopes,
    })
}

// ---------------------------------------------------------------------------
// Assembly and validation
// ---------------------------------------------------------------------------

fn assemble(
    header: EnvelopeHeader,
    records: Vec<EnvelopeRecord>,
    relations: Vec<EnvelopeRelation>,
) -> ContextResult<Envelope> {
    if let Some(scope) = &header.scope {
        scope.validate()?;
    }

    let mut record_ids: BTreeSet<MemoryId> = BTreeSet::new();
    for record in &records {
        if !record_ids.insert(record.id.clone()) {
            return Err(ContextError::InvalidEnvelope(format!(
                "duplicate record id {}",
                record.id
            )));
        }
    }

    let mut relation_ids: BTreeSet<String> = BTreeSet::new();
    for relation in &relations {
        if relation.id.trim().is_empty() {
            return Err(ContextError::InvalidEnvelope(
                "relation id must not be empty".to_string(),
            ));
        }
        if !relation_ids.insert(relation.id.clone()) {
            return Err(ContextError::InvalidEnvelope(format!(
                "duplicate relation id {}",
                relation.id
            )));
        }
    }

    for relation in &relations {
        validate_relation(relation, &record_ids)?;
    }
    for record in &records {
        record.validate()?;
    }

    let mut envelope = Envelope {
        envelope_version: ENVELOPE_VERSION,
        agent: header.agent,
        created_at: header.created_at,
        scope: header.scope,
        records,
        relations,
    };
    envelope
        .records
        .sort_by(|left, right| left.id.cmp(&right.id));
    envelope
        .relations
        .sort_by(|left, right| left.id.cmp(&right.id));
    Ok(envelope)
}

fn validate_relation(
    relation: &EnvelopeRelation,
    record_ids: &BTreeSet<MemoryId>,
) -> ContextResult<()> {
    let subject = format!("relation {}", relation.id);
    if !record_ids.contains(&relation.from) {
        return Err(ContextError::InvalidEnvelope(format!(
            "{subject}: unknown endpoint {}",
            relation.from
        )));
    }
    if !record_ids.contains(&relation.to) {
        return Err(ContextError::InvalidEnvelope(format!(
            "{subject}: unknown endpoint {}",
            relation.to
        )));
    }
    if relation.from == relation.to {
        return Err(ContextError::InvalidEnvelope(format!(
            "{subject}: self-loop on {}",
            relation.from
        )));
    }
    validate_score(&subject, "weight", relation.weight, 0.0, 1.0)
}

fn validate_score(subject: &str, name: &str, value: f64, low: f64, high: f64) -> ContextResult<()> {
    if !value.is_finite() {
        return Err(ContextError::InvalidEnvelope(format!(
            "{subject}: {name} must be a finite number, got {value}"
        )));
    }
    if value < low || value > high {
        return Err(ContextError::InvalidEnvelope(format!(
            "{subject}: {name} {value} out of range [{low}, {high}]"
        )));
    }
    Ok(())
}

fn revalidate(envelope: &Envelope) -> ContextResult<Envelope> {
    if envelope.envelope_version != ENVELOPE_VERSION {
        return Err(ContextError::InvalidEnvelope(format!(
            "envelope: envelope_version {} unsupported; this build reads version {ENVELOPE_VERSION}",
            envelope.envelope_version
        )));
    }
    assemble(
        EnvelopeHeader {
            agent: envelope.agent.clone(),
            created_at: envelope.created_at,
            scope: envelope.scope.clone(),
        },
        envelope.records.clone(),
        envelope.relations.clone(),
    )
}

fn check_scope_crossing(incoming: &Envelope, guard: &ScopeGuard) -> ContextResult<()> {
    if let Some(scope) = &incoming.scope {
        let visibility = scope.visibility.as_deref().map(str::trim);
        if visibility == Some("private") && &incoming.agent != guard.agent() {
            return Err(ContextError::ScopeViolation {
                agent: guard.agent().to_string(),
                action: ScopeAction::Read.as_str(),
                subject: format!("envelope scope of {}", incoming.agent),
            });
        }
    }
    for record in &incoming.records {
        if let Some(scope) = &record.scope {
            guard.authorize_write(scope, &format!("record {}", record.id))?;
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// JSON parsing helpers
// ---------------------------------------------------------------------------

fn parse_record_id(value: Option<&Value>) -> ContextResult<MemoryId> {
    match value {
        Some(Value::String(text)) => {
            if text.trim().is_empty() {
                return Err(ContextError::InvalidEnvelope(
                    "record id must not be empty".to_string(),
                ));
            }
            Ok(MemoryId::new(text.clone())?)
        }
        other => Err(ContextError::InvalidEnvelope(format!(
            "record id must be a non-empty string, got {}",
            json_repr(other)
        ))),
    }
}

fn parse_relation_id(object: &Map<String, Value>) -> ContextResult<String> {
    match object.get("id") {
        None | Some(Value::Null) => Ok(format!(
            "rel:{}->{}:{}",
            scalar_text(object.get("from")),
            scalar_text(object.get("to")),
            scalar_text(object.get("kind"))
        )),
        Some(Value::String(text)) => {
            if text.trim().is_empty() {
                return Err(ContextError::InvalidEnvelope(
                    "relation id must not be empty".to_string(),
                ));
            }
            Ok(text.clone())
        }
        Some(other) => Err(ContextError::InvalidEnvelope(format!(
            "relation id must be a non-empty string, got {}",
            json_repr(Some(other))
        ))),
    }
}

fn scalar_text(value: Option<&Value>) -> String {
    match value {
        None | Some(Value::Null) => "None".to_string(),
        Some(Value::String(text)) => text.clone(),
        Some(other) => other.to_string(),
    }
}

fn parse_relation(
    object: &Map<String, Value>,
    record_ids: &BTreeSet<MemoryId>,
) -> ContextResult<EnvelopeRelation> {
    let relation_id = parse_relation_id(object)?;
    let subject = format!("relation {relation_id}");
    let from = parse_relation_endpoint(object, "from", &subject)?;
    let to = parse_relation_endpoint(object, "to", &subject)?;
    if !record_ids.contains(&from) {
        return Err(ContextError::InvalidEnvelope(format!(
            "{subject}: unknown endpoint {from}"
        )));
    }
    if !record_ids.contains(&to) {
        return Err(ContextError::InvalidEnvelope(format!(
            "{subject}: unknown endpoint {to}"
        )));
    }
    if from == to {
        return Err(ContextError::InvalidEnvelope(format!(
            "{subject}: self-loop on {from}"
        )));
    }
    let kind = parse_relation_kind(object.get("kind"), &subject)?;
    let weight = match object.get("weight") {
        None | Some(Value::Null) => DEFAULT_WEIGHT,
        Some(value) => parse_score(&subject, "weight", value, 0.0, 1.0)?,
    };
    let valid_from = parse_optional_instant(object, &subject, "valid_from")?;
    let invalid_at = parse_optional_instant(object, &subject, "invalid_at")?;
    Ok(EnvelopeRelation {
        id: relation_id,
        from,
        to,
        kind,
        weight,
        valid_from,
        invalid_at,
        extra: collect_extra(object, &RELATION_KEYS),
    })
}

fn parse_relation_endpoint(
    object: &Map<String, Value>,
    name: &str,
    subject: &str,
) -> ContextResult<MemoryId> {
    match object.get(name) {
        None | Some(Value::Null) => Err(ContextError::InvalidEnvelope(format!(
            "{subject}: {name} must not be empty"
        ))),
        Some(Value::String(text)) => {
            if text.trim().is_empty() {
                return Err(ContextError::InvalidEnvelope(format!(
                    "{subject}: {name} must not be empty"
                )));
            }
            Ok(MemoryId::new(text.clone())?)
        }
        Some(other) => Err(ContextError::InvalidEnvelope(format!(
            "{subject}: {name} must be a non-empty string, got {}",
            json_repr(Some(other))
        ))),
    }
}

fn parse_relation_kind(value: Option<&Value>, subject: &str) -> ContextResult<RelationKind> {
    match value {
        None | Some(Value::Null) => Err(ContextError::InvalidEnvelope(format!(
            "{subject}: kind is required"
        ))),
        Some(Value::String(text)) => RelationKind::ALL
            .iter()
            .find(|kind| kind.as_str() == text)
            .copied()
            .ok_or_else(|| {
                ContextError::InvalidEnvelope(format!(
                    "unknown relation kind {text:?}; expected one of {}",
                    list_vocabulary(&RelationKind::ALL.map(|kind| kind.as_str()))
                ))
            }),
        Some(other) => Err(ContextError::InvalidEnvelope(format!(
            "{subject}: kind must be a string, got {}",
            json_repr(Some(other))
        ))),
    }
}

fn parse_record(object: &Map<String, Value>) -> ContextResult<EnvelopeRecord> {
    let id = parse_record_id(object.get("id"))?;
    let subject = format!("record {id}");

    let title = match object.get("title") {
        None | Some(Value::Null) => {
            return Err(ContextError::InvalidEnvelope(format!(
                "{subject}: title is required"
            )));
        }
        Some(Value::String(text)) => text.clone(),
        Some(other) => {
            return Err(ContextError::InvalidEnvelope(format!(
                "{subject}: title must be a string, got {}",
                json_repr(Some(other))
            )));
        }
    };
    let content = match object.get("content") {
        None | Some(Value::Null) => {
            return Err(ContextError::InvalidEnvelope(format!(
                "{subject}: content is required"
            )));
        }
        Some(Value::String(text)) => text.clone(),
        Some(other) => {
            return Err(ContextError::InvalidEnvelope(format!(
                "{subject}: content must be a string, got {}",
                json_repr(Some(other))
            )));
        }
    };
    let source = match object.get("source") {
        None | Some(Value::Null) => String::new(),
        Some(Value::String(text)) => text.clone(),
        Some(other) => {
            return Err(ContextError::InvalidEnvelope(format!(
                "{subject}: source must be a string, got {}",
                json_repr(Some(other))
            )));
        }
    };
    let tags = match object.get("tags") {
        None | Some(Value::Null) => Vec::new(),
        Some(Value::Array(items)) => {
            let mut tags = Vec::with_capacity(items.len());
            for (index, tag) in items.iter().enumerate() {
                match tag {
                    Value::String(text) => tags.push(text.clone()),
                    other => {
                        return Err(ContextError::InvalidEnvelope(format!(
                            "{subject}: tag {index} must be a string, got {}",
                            json_repr(Some(other))
                        )));
                    }
                }
            }
            tags
        }
        Some(other) => {
            return Err(ContextError::InvalidEnvelope(format!(
                "{subject}: tags must be an array, got {}",
                json_type_name(other)
            )));
        }
    };
    let salience = match object.get("salience") {
        None | Some(Value::Null) => 0.0,
        Some(value) => parse_score(&subject, "salience", value, 0.0, 1.0)?,
    };
    let valence = match object.get("valence") {
        None | Some(Value::Null) => 0.0,
        Some(value) => parse_score(&subject, "valence", value, -1.0, 1.0)?,
    };
    let valid_from = parse_optional_instant(object, &subject, "valid_from")?;
    let invalid_at = parse_optional_instant(object, &subject, "invalid_at")?;
    let scope = match object.get("scope") {
        None | Some(Value::Null) => None,
        Some(value) => {
            let scope: Scope = serde_json::from_value(value.clone()).map_err(|error| {
                ContextError::InvalidEnvelope(format!("{subject}: malformed scope: {error}"))
            })?;
            scope.validate().map_err(|error| {
                ContextError::InvalidEnvelope(format!("{subject}: malformed scope: {error}"))
            })?;
            Some(scope)
        }
    };
    let provenance = match object.get("provenance") {
        None | Some(Value::Null) => None,
        Some(Value::Object(_)) => Some(
            serde_json::from_value::<Provenance>(object["provenance"].clone()).map_err(
                |error| {
                    ContextError::InvalidEnvelope(format!(
                        "{subject}: provenance is not a valid provenance document: {error}"
                    ))
                },
            )?,
        ),
        Some(other) => {
            return Err(ContextError::InvalidEnvelope(format!(
                "{subject}: provenance must be a mapping, got {}",
                json_type_name(other)
            )));
        }
    };
    Ok(EnvelopeRecord {
        id,
        title,
        content,
        source,
        tags,
        salience,
        valence,
        valid_from,
        invalid_at,
        scope,
        provenance,
        extra: collect_extra(object, &RECORD_KEYS),
    })
}

fn parse_scope_map(map: &Map<String, Value>) -> EnvelopeScope {
    let mut scope = EnvelopeScope::default();
    for (key, value) in map {
        match key.as_str() {
            "kind" => scope.kind = scope_field_text(value),
            "visibility" => scope.visibility = scope_field_text(value),
            _ => {
                scope.extra.insert(key.clone(), value.clone());
            }
        }
    }
    scope
}

fn scope_field_text(value: &Value) -> Option<String> {
    match value {
        Value::Null => None,
        Value::String(text) => Some(text.clone()),
        other => Some(other.to_string()),
    }
}

fn parse_score(
    subject: &str,
    name: &str,
    value: &Value,
    low: f64,
    high: f64,
) -> ContextResult<f64> {
    let Some(score) = value.as_f64() else {
        return Err(ContextError::InvalidEnvelope(format!(
            "{subject}: {name} must be a finite number, got {}",
            json_repr(Some(value))
        )));
    };
    validate_score(subject, name, score, low, high)?;
    Ok(score)
}

fn parse_instant(subject: &str, name: &str, value: &Value) -> ContextResult<Timestamp> {
    match value {
        Value::Number(number) => {
            let millis = number.as_i64().ok_or_else(|| {
                ContextError::InvalidEnvelope(format!(
                    "{subject}: {name} must be an integer millisecond instant, got {value}"
                ))
            })?;
            Ok(Timestamp::from_millis(millis)?)
        }
        Value::String(text) => {
            if text.trim().is_empty() {
                return Err(ContextError::InvalidEnvelope(format!(
                    "{subject}: {name} must not be empty"
                )));
            }
            let millis = parse_millis(text).ok_or_else(|| {
                ContextError::InvalidEnvelope(format!(
                    "{subject}: {name} must be an ISO-8601 instant, got {text:?}"
                ))
            })?;
            Ok(Timestamp::from_millis(millis)?)
        }
        other => Err(ContextError::InvalidEnvelope(format!(
            "{subject}: {name} must be a string, got {}",
            json_repr(Some(other))
        ))),
    }
}

fn parse_optional_instant(
    object: &Map<String, Value>,
    subject: &str,
    name: &str,
) -> ContextResult<Option<Timestamp>> {
    match object.get(name) {
        None | Some(Value::Null) => Ok(None),
        Some(value) => Ok(Some(parse_instant(subject, name, value)?)),
    }
}

fn collect_extra(object: &Map<String, Value>, known: &[&str]) -> Map<String, Value> {
    let mut extra = Map::new();
    for (key, value) in object {
        if !known.contains(&key.as_str()) {
            extra.insert(key.clone(), value.clone());
        }
    }
    extra
}

fn record_value(record: &EnvelopeRecord) -> ContextResult<Value> {
    serde_json::to_value(record).map_err(|error| {
        ContextError::InvalidEnvelope(format!("record serialization failed: {error}"))
    })
}

fn relation_value(relation: &EnvelopeRelation) -> ContextResult<Value> {
    serde_json::to_value(relation).map_err(|error| {
        ContextError::InvalidEnvelope(format!("relation serialization failed: {error}"))
    })
}

fn json_type_name(value: &Value) -> &'static str {
    match value {
        Value::Null => "null",
        Value::Bool(_) => "boolean",
        Value::Number(_) => "number",
        Value::String(_) => "string",
        Value::Array(_) => "array",
        Value::Object(_) => "object",
    }
}

fn json_repr(value: Option<&Value>) -> String {
    match value {
        None | Some(Value::Null) => "null".to_string(),
        Some(Value::String(text)) => format!("{text:?}"),
        Some(other) => other.to_string(),
    }
}
