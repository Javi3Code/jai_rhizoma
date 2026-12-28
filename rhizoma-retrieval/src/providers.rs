//! Injected data/provider ports and the deterministic in-memory record set.
//!
//! ADR-003 rule 2: `rhizoma-retrieval` never depends on `rhizoma-storage` or
//! `rhizoma-memory`; it reads through these traits, injected at composition
//! time. ADR-008: absent capabilities prune strategies and the plan records the
//! closed reason why, so every port is optional at the composition site.
//!
//! The one implementation shipped here is [`RecordSet`]: a deterministic,
//! I/O-free record source that scores candidates with the lexical layer's own
//! overlap coefficient ([`rhizoma_index::keyword_score`]) and selects its pool
//! by the documented total order (score descending, id ascending). The provider
//! ports ([`Embedder`], [`Reranker`], [`VectorSource`], [`GraphProvider`]) are
//! declared here and implemented by the AI/graph composition crates; this crate
//! ships no simulated model.

use rhizoma_domain::{MemoryId, MemoryKind, Timestamp};
use rhizoma_vector::VectorEntry;

use crate::error::RetrievalResult;
use crate::query::QueryFeatures;

/// One candidate record surfaced by the injected record provider.
#[derive(Debug, Clone, PartialEq)]
pub struct Candidate {
    /// Canonical record identifier.
    pub id: MemoryId,
    /// Optional short title.
    pub title: String,
    /// Canonical text content.
    pub content: String,
    /// Memory taxonomy kind (A–H); strategies filter on it.
    pub kind: MemoryKind,
    /// Indexed entity keys of the record.
    pub entities: Vec<String>,
    /// When the record was first recorded, when the provider exposes it.
    pub created_at: Option<Timestamp>,
    /// When the record was last updated, when the provider exposes it.
    pub updated_at: Option<Timestamp>,
}

impl Candidate {
    /// Builds a candidate with no title, entities or instants.
    pub fn new(id: MemoryId, content: impl Into<String>, kind: MemoryKind) -> Self {
        Self {
            id,
            title: String::new(),
            content: content.into(),
            kind,
            entities: Vec::new(),
            created_at: None,
            updated_at: None,
        }
    }

    /// Sets the title.
    pub fn with_title(mut self, title: impl Into<String>) -> Self {
        self.title = title.into();
        self
    }

    /// Sets the entity keys.
    pub fn with_entities(mut self, entities: Vec<String>) -> Self {
        self.entities = entities;
        self
    }

    /// Sets the record-time instants.
    pub fn with_instants(mut self, created_at: Timestamp, updated_at: Timestamp) -> Self {
        self.created_at = Some(created_at);
        self.updated_at = Some(updated_at);
        self
    }

    /// The most recent instant the record exposes (`updated_at` first).
    pub fn latest_instant(&self) -> Option<Timestamp> {
        self.updated_at.or(self.created_at)
    }
}

/// What the engine asks the record provider for.
#[derive(Debug, Clone, PartialEq)]
pub struct CandidateRequest {
    /// The query text verbatim.
    pub query: String,
    /// The analysed features of the query.
    pub features: QueryFeatures,
    /// Maximum pool width (`pool_width`, separated from `top_k`).
    pub pool_width: usize,
    /// Kinds the plan restricts the pool to (empty means every kind).
    pub kinds: Vec<MemoryKind>,
}

/// Record provider port: the only data source of the retrieval engine.
pub trait RecordProvider: Send + Sync {
    /// Returns the candidate pool for `request`, at most `pool_width` rows.
    fn candidates(&self, request: &CandidateRequest) -> RetrievalResult<Vec<Candidate>>;
}

/// Role of an embedding request (ADR-009: query and document roles differ).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum EmbedRole {
    /// The query side of a symmetric or asymmetric embedding model.
    Query,
    /// The document side.
    Document,
}

/// Embedding provider port (implemented by `rhizoma-ai` at composition time).
pub trait Embedder: Send + Sync {
    /// Embeds a batch of texts under one role.
    fn embed(&self, texts: &[String], role: EmbedRole) -> RetrievalResult<Vec<Vec<f32>>>;

    /// Stable provider name reported in the explanation trace.
    fn name(&self) -> String;
}

/// Rerank provider port (implemented by `rhizoma-ai` at composition time).
pub trait Reranker: Send + Sync {
    /// Scores `documents` against `query`; the returned vector is aligned with
    /// `documents` and every score is clipped into `[0, 1]` by the engine.
    fn rerank(&self, query: &str, documents: &[String]) -> RetrievalResult<Vec<f64>>;

    /// Stable provider name reported in the explanation trace.
    fn name(&self) -> String;
}

/// Vector sidecar port: the corpus embeddings the semantic strategy scans.
pub trait VectorSource: Send + Sync {
    /// Returns the vectors for `ids`; ids without a vector are simply absent.
    fn vectors(&self, ids: &[MemoryId]) -> RetrievalResult<Vec<VectorEntry>>;

    /// Opt-in expansion over exact authorized texts. Never resolve a newer
    /// document by ID alone: the replacement may no longer be visible.
    /// Unsupported sources must fall back to lexical results.
    fn snapshot_vectors(&self, _rows: &[&Candidate]) -> RetrievalResult<Vec<VectorEntry>> {
        Err(crate::RetrievalError::VectorFailed(
            "source does not support snapshot vectors".into(),
        ))
    }
}

/// What the engine asks the graph provider for.
#[derive(Debug, Clone, PartialEq)]
pub struct GraphRequest {
    /// The query text verbatim.
    pub query: String,
    /// The folded query terms.
    pub terms: Vec<String>,
    /// Bounded expansion depth (one hop by default, ADR-008).
    pub max_depth: u32,
}

/// One record reached through the graph, with its bounded relation weight.
#[derive(Debug, Clone, PartialEq)]
pub struct GraphRelation {
    /// Reached record identifier.
    pub id: MemoryId,
    /// Relation weight within `[0, 1]`.
    pub weight: f64,
}

/// Graph provider port (implemented over `rhizoma-graph` at composition time).
pub trait GraphProvider: Send + Sync {
    /// Returns the records related to the query seeds within `max_depth` hops.
    fn related(&self, request: &GraphRequest) -> RetrievalResult<Vec<GraphRelation>>;
}

/// Deterministic in-memory record set: the lexical floor's candidate provider.
///
/// `candidates` restricts to the requested kinds, scores every row with
/// [`rhizoma_index::keyword_score`] (the audited keyword provider's own overlap
/// coefficient), drops rows with a zero score when the query has terms, and
/// keeps at most `pool_width` rows in the documented total order (score
/// descending, then record id ascending). No clock, no randomness, no I/O.
#[derive(Debug, Clone, Default)]
pub struct RecordSet {
    pub(crate) records: Vec<Candidate>,
    pub(crate) over_budget: bool,
}

impl RecordSet {
    /// Builds a record set from its candidates.
    pub fn new(records: Vec<Candidate>) -> Self {
        Self {
            records,
            over_budget: false,
        }
    }

    /// Number of records held.
    pub fn len(&self) -> usize {
        self.records.len()
    }

    /// Whether the set is empty.
    pub fn is_empty(&self) -> bool {
        self.records.is_empty()
    }
}

impl RecordProvider for RecordSet {
    fn candidates(&self, request: &CandidateRequest) -> RetrievalResult<Vec<Candidate>> {
        let mut scored: Vec<(f64, &Candidate)> = self
            .records
            .iter()
            .filter(|record| request.kinds.is_empty() || request.kinds.contains(&record.kind))
            .map(|record| {
                (
                    rhizoma_index::keyword_score(&request.query, &record.content),
                    record,
                )
            })
            .filter(|(score, _)| request.features.n_terms == 0 || *score > 0.0)
            .collect();
        scored.sort_by(|(left_score, left), (right_score, right)| {
            right_score
                .total_cmp(left_score)
                .then_with(|| left.id.cmp(&right.id))
        });
        Ok(scored
            .into_iter()
            .take(request.pool_width)
            .map(|(_, record)| record.clone())
            .collect())
    }
}
