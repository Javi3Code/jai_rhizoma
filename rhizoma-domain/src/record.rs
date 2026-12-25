//! The canonical unified memory record (ADR-004).
//!
//! One record shape for all eight memory kinds, one history table and one edge
//! table: every kind shares this type and its invariants live here, never in a
//! caller and never in SQL column constraints. `MemoryRecord::validate` is the
//! single place every invariant is enforced.

use std::collections::BTreeSet;
use std::time::Duration;

use serde::{Deserialize, Serialize};

use crate::error::{DomainError, DomainResult};
use crate::ids::{AgentId, EntityKey, MAX_ID_LEN, MemoryId, validate_token};

use crate::scope::Scope;
use crate::time::{BiTemporal, Timestamp};
use crate::vocab::{MemoryKind, MemoryStatus, RelationKind, RetentionClass};

/// Where a record or edge came from (format, store, original key).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SourceRef {
    /// Producing system or format (e.g. `rhizoma`, `engram`, `import`).
    pub system: String,
    /// Provenance store the record was read from, when applicable.
    pub store: Option<String>,
    /// Original key inside that store, when applicable.
    pub original_key: Option<String>,
}

impl SourceRef {
    /// Validated constructor.
    pub fn new(
        system: impl Into<String>,
        store: Option<String>,
        original_key: Option<String>,
    ) -> DomainResult<Self> {
        let source = Self {
            system: system.into(),
            store,
            original_key,
        };
        source.validate()?;
        Ok(source)
    }

    /// Rejects blank, oversized or control-character fields.
    pub fn validate(&self) -> DomainResult<()> {
        validate_token(&self.system, "source", MAX_ID_LEN)?;
        if let Some(store) = &self.store {
            validate_token(store, "store", MAX_ID_LEN)?;
        }
        if let Some(original_key) = &self.original_key {
            validate_token(original_key, "original_key", MAX_ID_LEN)?;
        }
        Ok(())
    }
}

/// Kind of a write recorded in the provenance chain (ADR-011).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OpKind {
    /// Record creation.
    Create,
    /// Record update (new version appended).
    Update,
    /// Version invalidation.
    Invalidate,
    /// Merge of several contributors.
    Merge,
    /// Quarantine.
    Quarantine,
    /// Logical purge.
    Purge,
    /// Import through a compatibility adapter.
    Import,
    /// Visibility sharing change.
    Share,
}

/// One attributed write in a record's provenance chain.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Contribution {
    /// Agent that performed the write.
    pub actor: AgentId,
    /// Instant of the write (injected clock).
    pub at: Timestamp,
    /// Operation performed.
    pub operation: OpKind,
    /// Source used by that operation, when applicable.
    pub source: Option<SourceRef>,
}

impl Contribution {
    /// Creates a contribution.
    pub fn new(
        actor: AgentId,
        at: Timestamp,
        operation: OpKind,
        source: Option<SourceRef>,
    ) -> Self {
        Self {
            actor,
            at,
            operation,
            source,
        }
    }

    /// Validates the optional source reference.
    pub fn validate(&self) -> DomainResult<()> {
        if let Some(source) = &self.source {
            source.validate()?;
        }
        Ok(())
    }
}

/// Provenance of a record: its source plus the attributed contributions (ADR-011).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Provenance {
    /// Originating source.
    pub source: SourceRef,
    /// Attributed writes, kept in order; a merge keeps every contributor.
    pub contributions: Vec<Contribution>,
}

impl Provenance {
    /// Creates a provenance chain from a source.
    pub fn new(source: SourceRef) -> Self {
        Self {
            source,
            contributions: Vec::new(),
        }
    }

    /// Appends one contribution.
    pub fn with_contribution(mut self, contribution: Contribution) -> Self {
        self.contributions.push(contribution);
        self
    }

    /// Validates the source and every contribution.
    pub fn validate(&self) -> DomainResult<()> {
        self.source.validate()?;
        for contribution in &self.contributions {
            contribution.validate()?;
        }
        Ok(())
    }
}

/// A weighted typed edge between two records (ADR-004 edge table).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Relation {
    /// Source record of the edge.
    pub from: MemoryId,
    /// Target record of the edge.
    pub to: MemoryId,
    /// Closed edge kind.
    pub kind: RelationKind,
    /// Edge weight within `[0, 1]`.
    pub weight: f64,
    /// Provenance of the edge.
    pub provenance: SourceRef,
}

impl Relation {
    /// Validated constructor: the weight must be finite and within `[0, 1]`.
    pub fn new(
        from: MemoryId,
        to: MemoryId,
        kind: RelationKind,
        weight: f64,
        provenance: SourceRef,
    ) -> DomainResult<Self> {
        validate_score("relation.weight", weight)?;
        provenance.validate()?;
        Ok(Self {
            from,
            to,
            kind,
            weight,
            provenance,
        })
    }

    /// Validates the weight and the provenance.
    pub fn validate(&self) -> DomainResult<()> {
        validate_score("relation.weight", self.weight)?;
        self.provenance.validate()
    }
}

/// Retention policy of a record: closed class plus optional TTL and compression delay.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RetentionPolicy {
    /// Closed retention class.
    pub class: RetentionClass,
    /// Time to live, when the class expires.
    pub ttl: Option<Duration>,
    /// Delay after which the record may be compressed, when applicable.
    pub compress_after: Option<Duration>,
}

impl Default for RetentionPolicy {
    fn default() -> Self {
        Self {
            class: RetentionClass::Canonical,
            ttl: None,
            compress_after: None,
        }
    }
}

impl RetentionPolicy {
    /// Validated constructor: `compress_after` may not exceed `ttl`.
    pub fn new(
        class: RetentionClass,
        ttl: Option<Duration>,
        compress_after: Option<Duration>,
    ) -> DomainResult<Self> {
        let policy = Self {
            class,
            ttl,
            compress_after,
        };
        policy.validate()?;
        Ok(policy)
    }

    /// Rejects a compression delay beyond the TTL.
    pub fn validate(&self) -> DomainResult<()> {
        if let (Some(ttl), Some(compress_after)) = (self.ttl, self.compress_after) {
            if compress_after > ttl {
                return Err(DomainError::InvalidTimeRange(
                    "retention compress_after exceeds ttl".to_string(),
                ));
            }
        }
        Ok(())
    }
}

/// Current schema version of every [`KindBody`] payload (ADR-004).
///
/// A body shape change requires bumping this version and adding an ADR-005
/// history-aware migration; bodies whose version is not [`KIND_BODY_VERSION`]
/// are rejected by [`KindBody::validate`].
pub const KIND_BODY_VERSION: u32 = 1;

/// Typed, versioned body of an `Episodic` record (kind A): the session that
/// produced the episode, its participants, its turns and an optional derived gist.
///
/// Invariants: `kind_version == KIND_BODY_VERSION`, non-blank `session_id`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EpisodicBody {
    /// Body schema version ([`KIND_BODY_VERSION`]).
    pub kind_version: u32,
    /// Session that produced the episode.
    pub session_id: String,
    /// Agents that took part in the episode.
    pub participants: Vec<AgentId>,
    /// Ordered turns of the episode.
    pub turns: Vec<String>,
    /// Derived summary, when the episode has been consolidated.
    pub derived_gist: Option<String>,
}

impl EpisodicBody {
    /// Validated constructor at [`KIND_BODY_VERSION`].
    pub fn new(
        session_id: impl Into<String>,
        participants: Vec<AgentId>,
        turns: Vec<String>,
        derived_gist: Option<String>,
    ) -> DomainResult<Self> {
        let body = Self {
            kind_version: KIND_BODY_VERSION,
            session_id: session_id.into(),
            participants,
            turns,
            derived_gist,
        };
        body.validate()?;
        Ok(body)
    }

    /// Enforces the episodic body invariants.
    pub fn validate(&self) -> DomainResult<()> {
        validate_kind_version("episodic", self.kind_version)?;
        require_token("episodic", "session_id", &self.session_id)
    }
}

/// Typed, versioned body of a `Semantic` record (kind B): a concept, its
/// definition and the optional domain it belongs to.
///
/// Invariants: `kind_version == KIND_BODY_VERSION`, non-blank `concept` and
/// non-blank `definition`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SemanticBody {
    /// Body schema version ([`KIND_BODY_VERSION`]).
    pub kind_version: u32,
    /// Concept the record is about.
    pub concept: String,
    /// Definition of that concept.
    pub definition: String,
    /// Optional domain of the concept (e.g. `preferences`).
    pub domain: Option<String>,
}

impl SemanticBody {
    /// Validated constructor at [`KIND_BODY_VERSION`].
    pub fn new(
        concept: impl Into<String>,
        definition: impl Into<String>,
        domain: Option<String>,
    ) -> DomainResult<Self> {
        let body = Self {
            kind_version: KIND_BODY_VERSION,
            concept: concept.into(),
            definition: definition.into(),
            domain,
        };
        body.validate()?;
        Ok(body)
    }

    /// Enforces the semantic body invariants.
    pub fn validate(&self) -> DomainResult<()> {
        validate_kind_version("semantic", self.kind_version)?;
        require_token("semantic", "concept", &self.concept)?;
        require_non_blank("semantic", "definition", &self.definition)
    }
}

/// Typed, versioned body of a `Procedural` record (kind C): ordered steps,
/// preconditions and an optional expected outcome.
///
/// Invariants: `kind_version == KIND_BODY_VERSION`, at least one step and every
/// step non-blank.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProceduralBody {
    /// Body schema version ([`KIND_BODY_VERSION`]).
    pub kind_version: u32,
    /// Ordered steps of the procedure.
    pub steps: Vec<String>,
    /// Conditions that must hold before the procedure runs.
    pub preconditions: Vec<String>,
    /// Expected outcome of the procedure, when stated.
    pub expected_outcome: Option<String>,
}

impl ProceduralBody {
    /// Validated constructor at [`KIND_BODY_VERSION`].
    pub fn new(
        steps: Vec<String>,
        preconditions: Vec<String>,
        expected_outcome: Option<String>,
    ) -> DomainResult<Self> {
        let body = Self {
            kind_version: KIND_BODY_VERSION,
            steps,
            preconditions,
            expected_outcome,
        };
        body.validate()?;
        Ok(body)
    }

    /// Enforces the procedural body invariants.
    pub fn validate(&self) -> DomainResult<()> {
        validate_kind_version("procedural", self.kind_version)?;
        if self.steps.is_empty() {
            return Err(DomainError::InvalidKindBody {
                kind: "procedural",
                reason: "requires at least one step".to_string(),
            });
        }
        for step in &self.steps {
            require_non_blank("procedural", "step", step)?;
        }
        Ok(())
    }
}

/// One state of a [`TemporalBody`]: a value with the window during which it held.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TemporalState {
    /// The value that held during the window.
    pub value: String,
    /// First instant the value held, when bounded below.
    pub valid_from: Option<Timestamp>,
    /// Last instant the value held, when bounded above.
    pub valid_until: Option<Timestamp>,
}

impl TemporalState {
    /// Unchecked helper used by callers that validate the enclosing body.
    pub fn new(value: impl Into<String>, valid_from: Option<Timestamp>, valid_until: Option<Timestamp>) -> Self {
        Self {
            value: value.into(),
            valid_from,
            valid_until,
        }
    }
}

/// Typed, versioned body of a `Temporal` record (kind D): the series of states the
/// value went through, keeping its history.
///
/// Invariants: `kind_version == KIND_BODY_VERSION`, at least one state, every
/// state non-blank, and no state with an inverted validity window.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TemporalBody {
    /// Body schema version ([`KIND_BODY_VERSION`]).
    pub kind_version: u32,
    /// Ordered states of the series.
    pub states: Vec<TemporalState>,
}

impl TemporalBody {
    /// Validated constructor at [`KIND_BODY_VERSION`].
    pub fn new(states: Vec<TemporalState>) -> DomainResult<Self> {
        let body = Self {
            kind_version: KIND_BODY_VERSION,
            states,
        };
        body.validate()?;
        Ok(body)
    }

    /// Enforces the temporal body invariants.
    pub fn validate(&self) -> DomainResult<()> {
        validate_kind_version("temporal", self.kind_version)?;
        if self.states.is_empty() {
            return Err(DomainError::InvalidKindBody {
                kind: "temporal",
                reason: "requires at least one state".to_string(),
            });
        }
        for state in &self.states {
            require_non_blank("temporal", "state.value", &state.value)?;
            if let (Some(from), Some(until)) = (state.valid_from, state.valid_until) {
                if from > until {
                    return Err(DomainError::InvalidTimeRange(format!(
                        "temporal state validity {} is later than {}",
                        from.millis(),
                        until.millis()
                    )));
                }
            }
        }
        Ok(())
    }
}

/// Typed, versioned body of a `Prospective` record (kind E): an intention,
/// commitment, task or future event.
///
/// Invariants: `kind_version == KIND_BODY_VERSION`, non-blank `status`, and at
/// least one of `due_at` or `trigger` (a prospective record must be reachable by
/// time or by condition).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProspectiveBody {
    /// Body schema version ([`KIND_BODY_VERSION`]).
    pub kind_version: u32,
    /// Lifecycle of the intention (e.g. `pending`, `completed`, `cancelled`).
    pub status: String,
    /// Instant at which the intention becomes due, when time-bound.
    pub due_at: Option<Timestamp>,
    /// Condition that fires the intention, when event-bound.
    pub trigger: Option<String>,
    /// Instant at which the intention was completed, when it was.
    pub completed_at: Option<Timestamp>,
}

impl ProspectiveBody {
    /// Validated constructor at [`KIND_BODY_VERSION`].
    pub fn new(
        status: impl Into<String>,
        due_at: Option<Timestamp>,
        trigger: Option<String>,
        completed_at: Option<Timestamp>,
    ) -> DomainResult<Self> {
        let body = Self {
            kind_version: KIND_BODY_VERSION,
            status: status.into(),
            due_at,
            trigger,
            completed_at,
        };
        body.validate()?;
        Ok(body)
    }

    /// Enforces the prospective body invariants.
    pub fn validate(&self) -> DomainResult<()> {
        validate_kind_version("prospective", self.kind_version)?;
        require_token("prospective", "status", &self.status)?;
        if let Some(trigger) = &self.trigger {
            require_token("prospective", "trigger", trigger)?;
        }
        if self.due_at.is_none() && self.trigger.is_none() {
            return Err(DomainError::InvalidKindBody {
                kind: "prospective",
                reason: "requires due_at or trigger".to_string(),
            });
        }
        Ok(())
    }
}

/// Typed, versioned body of a `Working` record (kind F): task or session context.
///
/// Invariants: `kind_version == KIND_BODY_VERSION`, non-blank `owner_session` and
/// `ttl_ms > 0`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WorkingBody {
    /// Body schema version ([`KIND_BODY_VERSION`]).
    pub kind_version: u32,
    /// Session or task that owns this working context.
    pub owner_session: String,
    /// Time to live of the context, in milliseconds; must be greater than zero.
    pub ttl_ms: u64,
    /// Token budget reserved for the context.
    pub token_budget: u32,
}

impl WorkingBody {
    /// Validated constructor at [`KIND_BODY_VERSION`].
    pub fn new(
        owner_session: impl Into<String>,
        ttl_ms: u64,
        token_budget: u32,
    ) -> DomainResult<Self> {
        let body = Self {
            kind_version: KIND_BODY_VERSION,
            owner_session: owner_session.into(),
            ttl_ms,
            token_budget,
        };
        body.validate()?;
        Ok(body)
    }

    /// Enforces the working body invariants.
    pub fn validate(&self) -> DomainResult<()> {
        validate_kind_version("working", self.kind_version)?;
        require_token("working", "owner_session", &self.owner_session)?;
        if self.ttl_ms == 0 {
            return Err(DomainError::InvalidKindBody {
                kind: "working",
                reason: "ttl_ms must be greater than zero".to_string(),
            });
        }
        Ok(())
    }
}

/// Typed, versioned body of a `Relational` record (kind G): a typed edge between
/// two entity endpoints.
///
/// Invariants: `kind_version == KIND_BODY_VERSION`, both endpoints present (the
/// pair is not optional) and distinct.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RelationalBody {
    /// Body schema version ([`KIND_BODY_VERSION`]).
    pub kind_version: u32,
    /// The two mandatory, distinct endpoints of the relation.
    pub endpoints: (EntityKey, EntityKey),
    /// Closed relation kind.
    pub relation_kind: RelationKind,
}

impl RelationalBody {
    /// Validated constructor at [`KIND_BODY_VERSION`].
    pub fn new(
        endpoints: (EntityKey, EntityKey),
        relation_kind: RelationKind,
    ) -> DomainResult<Self> {
        let body = Self {
            kind_version: KIND_BODY_VERSION,
            endpoints,
            relation_kind,
        };
        body.validate()?;
        Ok(body)
    }

    /// Enforces the relational body invariants.
    pub fn validate(&self) -> DomainResult<()> {
        validate_kind_version("relational", self.kind_version)?;
        if self.endpoints.0 == self.endpoints.1 {
            return Err(DomainError::InvalidKindBody {
                kind: "relational",
                reason: "requires two distinct endpoints".to_string(),
            });
        }
        Ok(())
    }
}

/// Typed, versioned body of a `Metamemory` record (kind H): what the system knows,
/// what it ignores and how well calibrated it is.
///
/// Invariants: `kind_version == KIND_BODY_VERSION`, `claims` empty (a metamemory
/// body describes the system's own knowledge and may not carry claims that are
/// themselves user facts) and `calibration_ece` within `[0, 1]` when present.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MetamemoryBody {
    /// Body schema version ([`KIND_BODY_VERSION`]).
    pub kind_version: u32,
    /// Known topics or capabilities.
    pub known: Vec<String>,
    /// Known gaps: topics the system does not know.
    pub unknown: Vec<String>,
    /// Expected calibration error within `[0, 1]`, when measured.
    pub calibration_ece: Option<f64>,
    /// Subject claims; must stay empty (ADR-004: metamemory may not carry claims
    /// that are themselves user facts).
    pub claims: Vec<String>,
}

impl MetamemoryBody {
    /// Validated constructor at [`KIND_BODY_VERSION`]; `claims` must be empty.
    pub fn new(
        known: Vec<String>,
        unknown: Vec<String>,
        calibration_ece: Option<f64>,
        claims: Vec<String>,
    ) -> DomainResult<Self> {
        let body = Self {
            kind_version: KIND_BODY_VERSION,
            known,
            unknown,
            calibration_ece,
            claims,
        };
        body.validate()?;
        Ok(body)
    }

    /// Enforces the metamemory body invariants.
    pub fn validate(&self) -> DomainResult<()> {
        validate_kind_version("metamemory", self.kind_version)?;
        if !self.claims.is_empty() {
            return Err(DomainError::InvalidKindBody {
                kind: "metamemory",
                reason: "must not carry claims: metamemory describes the system's knowledge, \
                         not facts about the user"
                    .to_string(),
            });
        }
        if let Some(calibration_ece) = self.calibration_ece {
            validate_score("calibration_ece", calibration_ece)?;
        }
        Ok(())
    }
}

/// Typed, versioned payload that discriminates the shape of each [`MemoryKind`]
/// (ADR-004). The body never carries the source of truth: `content` stays
/// mandatory and `kind` must match the body variant.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum KindBody {
    /// Kind A — episodic payload.
    Episodic(EpisodicBody),
    /// Kind B — semantic payload.
    Semantic(SemanticBody),
    /// Kind C — procedural payload.
    Procedural(ProceduralBody),
    /// Kind D — temporal payload.
    Temporal(TemporalBody),
    /// Kind E — prospective payload.
    Prospective(ProspectiveBody),
    /// Kind F — working payload.
    Working(WorkingBody),
    /// Kind G — relational payload.
    Relational(RelationalBody),
    /// Kind H — metamemory payload.
    Metamemory(MetamemoryBody),
}

impl KindBody {
    /// The [`MemoryKind`] this body variant belongs to.
    pub fn kind(&self) -> MemoryKind {
        match self {
            Self::Episodic(_) => MemoryKind::Episodic,
            Self::Semantic(_) => MemoryKind::Semantic,
            Self::Procedural(_) => MemoryKind::Procedural,
            Self::Temporal(_) => MemoryKind::Temporal,
            Self::Prospective(_) => MemoryKind::Prospective,
            Self::Working(_) => MemoryKind::Working,
            Self::Relational(_) => MemoryKind::Relational,
            Self::Metamemory(_) => MemoryKind::Metamemory,
        }
    }

    /// Closed variant name used in [`DomainError::KindBodyMismatch`] and in serde.
    pub fn variant_name(&self) -> &'static str {
        self.kind().as_str()
    }

    /// Body schema version carried by the payload.
    pub fn kind_version(&self) -> u32 {
        match self {
            Self::Episodic(body) => body.kind_version,
            Self::Semantic(body) => body.kind_version,
            Self::Procedural(body) => body.kind_version,
            Self::Temporal(body) => body.kind_version,
            Self::Prospective(body) => body.kind_version,
            Self::Working(body) => body.kind_version,
            Self::Relational(body) => body.kind_version,
            Self::Metamemory(body) => body.kind_version,
        }
    }

    /// Enforces every kind-specific body invariant.
    pub fn validate(&self) -> DomainResult<()> {
        match self {
            Self::Episodic(body) => body.validate(),
            Self::Semantic(body) => body.validate(),
            Self::Procedural(body) => body.validate(),
            Self::Temporal(body) => body.validate(),
            Self::Prospective(body) => body.validate(),
            Self::Working(body) => body.validate(),
            Self::Relational(body) => body.validate(),
            Self::Metamemory(body) => body.validate(),
        }
    }
}

/// The canonical unified memory record (ADR-004): one shape for all eight kinds.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MemoryRecord {
    /// Stable, content-independent identifier.
    pub id: MemoryId,
    /// Canonical text content (the only mandatory field).
    pub content: String,
    /// Memory taxonomy kind (A–H).
    pub kind: MemoryKind,
    /// Visibility scope.
    pub scope: Scope,
    /// Owning agent.
    pub owner: AgentId,
    /// Source and attributed contributions.
    pub provenance: Provenance,
    /// When the record was first recorded (injected clock).
    pub created_at: Timestamp,
    /// When this state was last updated (injected clock).
    pub updated_at: Timestamp,
    /// Bi-temporal state of this version (ADR-005).
    pub bi_temporal: BiTemporal,
    /// Confidence within `[0, 1]`.
    pub confidence: f64,
    /// Importance within `[0, 1]`.
    pub importance: f64,
    /// Normalized tags.
    pub tags: BTreeSet<String>,
    /// Indexed entity keys.
    pub entities: BTreeSet<EntityKey>,
    /// Typed edges to other records.
    pub relations: Vec<Relation>,
    /// References to other records.
    pub references: Vec<MemoryId>,
    /// Lifecycle status.
    pub status: MemoryStatus,
    /// Additive metadata with no hidden semantics.
    pub metadata: serde_json::Map<String, serde_json::Value>,
    /// Retention class and rules.
    pub retention_policy: RetentionPolicy,
    /// Typed, versioned payload; its variant must match `kind` (ADR-004).
    pub body: KindBody,
}

impl MemoryRecord {
    /// Creates a minimal `Active` record — confidence `1.0`, importance `0.5`,
    /// canonical retention class, empty collections and a bi-temporal state whose
    /// `record_time` is `created_at` — and enforces every invariant, including the
    /// kind/body match and the kind-specific body rules (ADR-004: invariants live
    /// in the domain constructor, never in a caller).
    // The constructor mirrors the record's mandatory identity fields one to one;
    // bundling them into a parameter struct would only move the same list.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        id: MemoryId,
        content: impl Into<String>,
        kind: MemoryKind,
        body: KindBody,
        scope: Scope,
        owner: AgentId,
        source: SourceRef,
        created_at: Timestamp,
    ) -> DomainResult<Self> {
        let record = Self {
            id,
            content: content.into(),
            kind,
            scope,
            owner,
            provenance: Provenance::new(source),
            created_at,
            updated_at: created_at,
            bi_temporal: BiTemporal::new(created_at),
            confidence: 1.0,
            importance: 0.5,
            tags: BTreeSet::new(),
            entities: BTreeSet::new(),
            relations: Vec::new(),
            references: Vec::new(),
            status: MemoryStatus::Active,
            metadata: serde_json::Map::new(),
            retention_policy: RetentionPolicy::default(),
            body,
        };
        record.validate()?;
        Ok(record)
    }

    /// Enforces every record invariant in one place. Deserialized records bypass
    /// [`MemoryRecord::new`], so this is the enforcement point on the serde path.
    pub fn validate(&self) -> DomainResult<()> {
        if self.content.trim().is_empty() {
            return Err(DomainError::EmptyContent);
        }
        if self.kind != self.body.kind() {
            return Err(DomainError::KindBodyMismatch {
                kind: self.kind.as_str(),
                body: self.body.variant_name(),
            });
        }
        self.body.validate()?;
        validate_score("confidence", self.confidence)?;
        validate_score("importance", self.importance)?;
        if self.created_at > self.updated_at {
            return Err(DomainError::InvalidTimeRange(format!(
                "created_at {} is later than updated_at {}",
                self.created_at.millis(),
                self.updated_at.millis()
            )));
        }
        self.bi_temporal.validate()?;
        if self.bi_temporal.record_time < self.created_at {
            return Err(DomainError::InvalidTimeRange(format!(
                "record_time {} precedes created_at {}",
                self.bi_temporal.record_time.millis(),
                self.created_at.millis()
            )));
        }
        self.scope.validate()?;
        self.validate_scope_ownership()?;
        self.provenance.validate()?;
        for tag in &self.tags {
            validate_token(tag, "tag", MAX_ID_LEN)?;
        }
        for relation in &self.relations {
            relation.validate()?;
        }
        for key in self.metadata.keys() {
            validate_token(key, "metadata", MAX_ID_LEN)?;
        }
        self.retention_policy.validate()?;
        let closed_status = matches!(
            self.status,
            MemoryStatus::Superseded | MemoryStatus::Purged
        );
        if closed_status && self.bi_temporal.invalidated_at.is_none() {
            return Err(DomainError::InvalidInvalidation(format!(
                "status {} requires an invalidation instant",
                self.status.as_str()
            )));
        }
        Ok(())
    }

    /// Returns a new `Superseded` record closed at `at`, leaving this value
    /// (the previous state) untouched so history is never mutated in place.
    pub fn with_invalidation(&self, at: Timestamp) -> DomainResult<Self> {
        let mut next = self.clone();
        next.bi_temporal = self.bi_temporal.invalidate(at)?;
        next.status = MemoryStatus::Superseded;
        if at > self.updated_at {
            next.updated_at = at;
        }
        next.validate()?;
        Ok(next)
    }

    /// As-of reconstruction on record time, delegated to [`BiTemporal::is_valid_at`].
    pub fn is_valid_at(&self, query_time: Timestamp) -> bool {
        self.bi_temporal.is_valid_at(query_time)
    }

    fn validate_scope_ownership(&self) -> DomainResult<()> {
        match &self.scope {
            Scope::Private(scope_owner) if scope_owner != &self.owner => {
                Err(DomainError::ScopeDenied {
                    agent: self.owner.to_string(),
                    action: "own a private scope it does not own",
                })
            }
            Scope::Shared(members) if !members.contains(&self.owner) => {
                Err(DomainError::ScopeDenied {
                    agent: self.owner.to_string(),
                    action: "own a shared scope without being a member",
                })
            }
            _ => Ok(()),
        }
    }
}

fn validate_score(field: &'static str, value: f64) -> DomainResult<()> {
    if value.is_finite() && (0.0..=1.0).contains(&value) {
        Ok(())
    } else {
        Err(DomainError::InvalidScore { field, value })
    }
}

/// Rejects a body whose `kind_version` is not the schema version this build knows.
fn validate_kind_version(kind: &'static str, version: u32) -> DomainResult<()> {
    if version != KIND_BODY_VERSION {
        return Err(DomainError::InvalidKindBody {
            kind,
            reason: format!("unsupported kind_version {version}, expected {KIND_BODY_VERSION}"),
        });
    }
    Ok(())
}

/// Rejects a blank, oversized or control-character token in a body field.
fn require_token(kind: &'static str, field: &'static str, value: &str) -> DomainResult<()> {
    validate_token(value, field, MAX_ID_LEN).map_err(|error| DomainError::InvalidKindBody {
        kind,
        reason: error.to_string(),
    })
}

/// Rejects an empty or whitespace-only text field in a body.
fn require_non_blank(kind: &'static str, field: &'static str, value: &str) -> DomainResult<()> {
    if value.trim().is_empty() {
        return Err(DomainError::InvalidKindBody {
            kind,
            reason: format!("{field} must not be empty"),
        });
    }
    Ok(())
}
