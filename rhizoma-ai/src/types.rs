//! Provider-independent value types of the AI provider layer (ADR-009).
//!
//! Nothing here names a vendor or a model: an [`Embedding`] is a vector of
//! floats, a [`RerankScore`] is `(index, score)`, and a [`ProviderKind`] says
//! which tier produced it.

use std::fmt;

use rhizoma_domain::DegradedReason;

/// The four provider tiers of ADR-009 (the ADR calls the same value a
/// `ProviderTier`; [`ProviderTier`] is exported as an alias).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ProviderKind {
    /// No model at all: BM25, rules, templates, the hashing floor.
    Deterministic,
    /// A server the user runs locally, reached over loopback HTTP.
    LoopbackHttp,
    /// In-process local inference (FASE 6, opt-in with recorded consent).
    LocalInProcess,
    /// An explicitly opted-in remote endpoint, key only from the environment.
    RemoteHttp,
}

/// The ADR-009 spelling of [`ProviderKind`].
pub type ProviderTier = ProviderKind;

impl ProviderKind {
    /// Every tier, in the ADR order.
    pub const ALL: [ProviderKind; 4] = [
        ProviderKind::Deterministic,
        ProviderKind::LoopbackHttp,
        ProviderKind::LocalInProcess,
        ProviderKind::RemoteHttp,
    ];

    /// Closed serialized name.
    #[must_use]
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Deterministic => "deterministic",
            Self::LoopbackHttp => "loopback_http",
            Self::LocalInProcess => "local_in_process",
            Self::RemoteHttp => "remote_http",
        }
    }
}

impl fmt::Display for ProviderKind {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

/// Role of an embedding request: a query carries a task, a document carries
/// content (the audited `EMBED_ROLES`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum EmbedRole {
    /// The query side of an embedding model.
    Query,
    /// The document side.
    Document,
}

impl EmbedRole {
    /// Closed serialized name.
    #[must_use]
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Query => "query",
            Self::Document => "document",
        }
    }
}

impl fmt::Display for EmbedRole {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

/// Capability a provider call serves; the capability name the audited
/// credential message and degradation record carry.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CapabilityKind {
    /// Embedding.
    Embed,
    /// Reranking.
    Rerank,
    /// Text completion.
    Complete,
    /// Entity extraction.
    Extract,
}

impl CapabilityKind {
    /// Every capability.
    pub const ALL: [CapabilityKind; 4] = [
        CapabilityKind::Embed,
        CapabilityKind::Rerank,
        CapabilityKind::Complete,
        CapabilityKind::Extract,
    ];

    /// Closed serialized name (the audited Python capability spelling).
    #[must_use]
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Embed => "embed",
            Self::Rerank => "rerank",
            Self::Complete => "complete",
            Self::Extract => "extract",
        }
    }
}

impl fmt::Display for CapabilityKind {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

/// One embedding vector, provider-independent.
#[derive(Debug, Clone, PartialEq)]
pub struct Embedding {
    values: Vec<f32>,
}

impl Embedding {
    /// Wraps a raw vector.
    #[must_use]
    pub fn new(values: Vec<f32>) -> Self {
        Self { values }
    }

    /// The raw components.
    #[must_use]
    pub fn values(&self) -> &[f32] {
        &self.values
    }

    /// Number of components.
    #[must_use]
    pub fn dim(&self) -> usize {
        self.values.len()
    }

    /// Euclidean norm.
    #[must_use]
    pub fn l2_norm(&self) -> f64 {
        self.values
            .iter()
            .map(|value| f64::from(*value) * f64::from(*value))
            .sum::<f64>()
            .sqrt()
    }

    /// Whether every component is zero (the null embedding).
    #[must_use]
    pub fn is_zero(&self) -> bool {
        self.values.iter().all(|value| *value == 0.0)
    }

    /// Cosine similarity, or `None` when the dimensions differ or either vector
    /// carries no direction (zero norm). Never panics and never fabricates a
    /// value out of a mismatch.
    #[must_use]
    pub fn cosine_similarity(&self, other: &Embedding) -> Option<f64> {
        if self.dim() != other.dim() {
            return None;
        }
        let left = self.l2_norm();
        let right = other.l2_norm();
        if left == 0.0 || right == 0.0 {
            return None;
        }
        let dot: f64 = self
            .values
            .iter()
            .zip(&other.values)
            .map(|(a, b)| f64::from(*a) * f64::from(*b))
            .sum();
        Some((dot / (left * right)).clamp(-1.0, 1.0))
    }
}

/// One rerank score: the position of the document in the request and its score.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RerankScore {
    /// Index into the request's `documents`.
    pub index: usize,
    /// Relevance score, as the provider reported it.
    pub score: f64,
}

impl RerankScore {
    /// Builds a score.
    #[must_use]
    pub fn new(index: usize, score: f64) -> Self {
        Self { index, score }
    }
}

/// One reported degradation: the closed reason, the capability that degraded and
/// the detail of the failure. A provider failure is a value, never a hard
/// failure of a basic operation (ADR-015).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Degradation {
    /// Closed degradation reason.
    pub reason: DegradedReason,
    /// Capability that degraded.
    pub capability: CapabilityKind,
    /// Human-readable detail (the provider error message).
    pub detail: String,
}
