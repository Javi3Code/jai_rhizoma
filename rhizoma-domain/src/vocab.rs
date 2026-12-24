//! Closed vocabularies shared across the workspace.
//!
//! Every variant serializes to the audited Python string verbatim (ADR-004,
//! ADR-008, ADR-015). Adding a name is a vocabulary change and must update the
//! freeze tests in `tests/vocab.rs`.

use serde::{Deserialize, Serialize};

/// Memory taxonomy A–H (ADR-004): one canonical record with a kind discriminator.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MemoryKind {
    /// A — experiences, events, conversations.
    Episodic,
    /// B — facts, concepts, knowledge.
    Semantic,
    /// C — procedures and reusable instructions.
    Procedural,
    /// D — time-varying information that keeps its history.
    Temporal,
    /// E — intentions, commitments, tasks, future events.
    Prospective,
    /// F — task or session context.
    Working,
    /// G — relations between entities and memories.
    Relational,
    /// H — what the system knows, ignores and how much it trusts.
    Metamemory,
}

impl MemoryKind {
    /// Every kind, in taxonomy order.
    pub const ALL: [MemoryKind; 8] = [
        MemoryKind::Episodic,
        MemoryKind::Semantic,
        MemoryKind::Procedural,
        MemoryKind::Temporal,
        MemoryKind::Prospective,
        MemoryKind::Working,
        MemoryKind::Relational,
        MemoryKind::Metamemory,
    ];

    /// Closed serialized name.
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Episodic => "episodic",
            Self::Semantic => "semantic",
            Self::Procedural => "procedural",
            Self::Temporal => "temporal",
            Self::Prospective => "prospective",
            Self::Working => "working",
            Self::Relational => "relational",
            Self::Metamemory => "metamemory",
        }
    }

    /// Taxonomy letter `A`..=`H`.
    pub fn type_letter(&self) -> char {
        match self {
            Self::Episodic => 'A',
            Self::Semantic => 'B',
            Self::Procedural => 'C',
            Self::Temporal => 'D',
            Self::Prospective => 'E',
            Self::Working => 'F',
            Self::Relational => 'G',
            Self::Metamemory => 'H',
        }
    }
}

/// Lifecycle status of a record (ADR-004: `Lifecycle`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MemoryStatus {
    /// Current, readable state.
    Active,
    /// Closed by a newer version; the history keeps both.
    Superseded,
    /// Merged into another record; provenance keeps every contributor.
    Merged,
    /// Isolated pending review; reversible.
    Quarantined,
    /// Logically purged with a verifiable deletion record.
    Purged,
}

impl MemoryStatus {
    /// Every status.
    pub const ALL: [MemoryStatus; 5] = [
        MemoryStatus::Active,
        MemoryStatus::Superseded,
        MemoryStatus::Merged,
        MemoryStatus::Quarantined,
        MemoryStatus::Purged,
    ];

    /// Closed serialized name.
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Active => "active",
            Self::Superseded => "superseded",
            Self::Merged => "merged",
            Self::Quarantined => "quarantined",
            Self::Purged => "purged",
        }
    }
}

/// Closed relation vocabulary (audited `RELATION_KINDS`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RelationKind {
    /// Generic mention.
    Mentions,
    /// Relation to a person entity.
    AboutPerson,
    /// Relation to a project entity.
    InProject,
    /// Ordering: this record precedes another.
    Precedes,
    /// Version chain: this record supersedes another.
    Supersedes,
    /// Incompatible claim at the same event time.
    Contradicts,
    /// Consolidation edge into a derived record.
    ConsolidatedInto,
}

impl RelationKind {
    /// Every relation kind.
    pub const ALL: [RelationKind; 7] = [
        RelationKind::Mentions,
        RelationKind::AboutPerson,
        RelationKind::InProject,
        RelationKind::Precedes,
        RelationKind::Supersedes,
        RelationKind::Contradicts,
        RelationKind::ConsolidatedInto,
    ];

    /// Closed serialized name.
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Mentions => "mentions",
            Self::AboutPerson => "about_person",
            Self::InProject => "in_project",
            Self::Precedes => "precedes",
            Self::Supersedes => "supersedes",
            Self::Contradicts => "contradicts",
            Self::ConsolidatedInto => "consolidated_into",
        }
    }
}

/// Closed conflict verdict vocabulary (audited `VERDICTS`, ADR-005).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ConflictVerdict {
    /// Incompatible claims over overlapping event time keep both sources.
    Contradiction,
    /// Incompatible claims over disjoint event time are a succession, not a conflict.
    TemporalChange,
    /// Compatible, mutually reinforcing claims.
    Complementary,
    /// Equivalent claims.
    Duplicate,
    /// Not enough evidence to decide.
    Unknown,
}

impl ConflictVerdict {
    /// Every verdict.
    pub const ALL: [ConflictVerdict; 5] = [
        ConflictVerdict::Contradiction,
        ConflictVerdict::TemporalChange,
        ConflictVerdict::Complementary,
        ConflictVerdict::Duplicate,
        ConflictVerdict::Unknown,
    ];

    /// Closed serialized name.
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Contradiction => "contradiction",
            Self::TemporalChange => "temporal_change",
            Self::Complementary => "complementary",
            Self::Duplicate => "duplicate",
            Self::Unknown => "unknown",
        }
    }
}

/// Closed degradation vocabulary (ADR-015: degradable conditions are values, not
/// errors). The first eight names are the audited `MEMORY_REASONS` verbatim; the
/// rest are the audited retrieval/provider names the design must preserve.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DegradedReason {
    /// The memory store is not available.
    MemoryUnavailable,
    /// No embeddings are available for the corpus.
    NoEmbeddings,
    /// The record has no content to embed or search.
    EmptyContent,
    /// Embedding dimensions do not match.
    DimensionMismatch,
    /// The candidate has no temporal fields.
    NoTemporalFields,
    /// There is no access history for this record.
    NoAccessHistory,
    /// The pair kind is not part of the closed vocabulary.
    UnknownPairKind,
    /// The LLM call budget was exhausted.
    LlmBudgetExhausted,
    /// No semantic provider is available; the keyword path answered.
    NoSemanticProvider,
    /// The graph provider is unavailable; graph expansion was skipped.
    GraphProviderUnavailable,
    /// The reranker provider returned no token vectors.
    ProviderWithoutTokenVectors,
    /// The Engram source database could not be opened.
    EngramUnavailable,
    /// The corpus produced an empty embedding batch.
    EmptyCorpusEmbedding,
    /// A provider call failed and the deterministic path continued.
    ProviderError,
    /// Retrieval produced no candidates.
    NoCandidates,
    /// Fusion degraded to a single available signal.
    DegradedFusion,
    /// A derived cache was corrupt and was ignored.
    CacheCorrupt,
}

impl DegradedReason {
    /// Every degraded reason.
    pub const ALL: [DegradedReason; 17] = [
        DegradedReason::MemoryUnavailable,
        DegradedReason::NoEmbeddings,
        DegradedReason::EmptyContent,
        DegradedReason::DimensionMismatch,
        DegradedReason::NoTemporalFields,
        DegradedReason::NoAccessHistory,
        DegradedReason::UnknownPairKind,
        DegradedReason::LlmBudgetExhausted,
        DegradedReason::NoSemanticProvider,
        DegradedReason::GraphProviderUnavailable,
        DegradedReason::ProviderWithoutTokenVectors,
        DegradedReason::EngramUnavailable,
        DegradedReason::EmptyCorpusEmbedding,
        DegradedReason::ProviderError,
        DegradedReason::NoCandidates,
        DegradedReason::DegradedFusion,
        DegradedReason::CacheCorrupt,
    ];

    /// Closed serialized name (the audited Python string).
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::MemoryUnavailable => "memory_unavailable",
            Self::NoEmbeddings => "no_embeddings",
            Self::EmptyContent => "empty_content",
            Self::DimensionMismatch => "dimension_mismatch",
            Self::NoTemporalFields => "no_temporal_fields",
            Self::NoAccessHistory => "no_access_history",
            Self::UnknownPairKind => "unknown_pair_kind",
            Self::LlmBudgetExhausted => "llm_budget_exhausted",
            Self::NoSemanticProvider => "no_semantic_provider",
            Self::GraphProviderUnavailable => "graph_provider_unavailable",
            Self::ProviderWithoutTokenVectors => "provider_without_token_vectors",
            Self::EngramUnavailable => "engram_unavailable",
            Self::EmptyCorpusEmbedding => "empty_corpus_embedding",
            Self::ProviderError => "provider_error",
            Self::NoCandidates => "no_candidates",
            Self::DegradedFusion => "degraded_fusion",
            Self::CacheCorrupt => "cache_corrupt",
        }
    }
}

/// Closed retention classes (ADR-004).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RetentionClass {
    /// Canonical knowledge: kept until superseded and purged explicitly.
    #[default]
    Canonical,
    /// Short-lived data with a TTL.
    Ephemeral,
    /// Bound to a session or working context.
    Session,
    /// Derived, rebuildable data (indexes, summaries).
    Derived,
}

impl RetentionClass {
    /// Every retention class.
    pub const ALL: [RetentionClass; 4] = [
        RetentionClass::Canonical,
        RetentionClass::Ephemeral,
        RetentionClass::Session,
        RetentionClass::Derived,
    ];

    /// Closed serialized name.
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Canonical => "canonical",
            Self::Ephemeral => "ephemeral",
            Self::Session => "session",
            Self::Derived => "derived",
        }
    }
}

/// Availability state of a capability (ADR-008/ADR-009 capability snapshot).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CapabilityState {
    /// The capability is present and usable.
    Available,
    /// The capability is absent; strategies that depend on it are pruned.
    Unavailable,
    /// The capability failed and degraded to the deterministic path.
    Degraded(DegradedReason),
}

impl CapabilityState {
    /// True only when the capability is present and usable.
    pub fn is_available(&self) -> bool {
        matches!(self, Self::Available)
    }

    /// The closed degradation reason, when the capability degraded.
    pub fn reason(&self) -> Option<DegradedReason> {
        match self {
            Self::Degraded(reason) => Some(*reason),
            _ => None,
        }
    }
}
