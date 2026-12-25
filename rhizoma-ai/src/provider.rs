//! The capability-oriented provider trait family (ADR-009): typed requests and
//! responses, a cheap offline `is_available()`, and no trait is ever required by
//! the storage or memory path — an absent capability prunes a strategy instead
//! of failing the operation.

use crate::error::ProviderResult;
use crate::types::{EmbedRole, Embedding, ProviderKind, RerankScore};

/// An embedding request: a batch of texts under one role.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EmbedRequest {
    /// The texts to embed, in caller order.
    pub texts: Vec<String>,
    /// What the texts are for (query side or document side).
    pub role: EmbedRole,
}

impl EmbedRequest {
    /// Builds a request for `texts` under `role`.
    #[must_use]
    pub fn new(texts: &[String], role: EmbedRole) -> Self {
        Self {
            texts: texts.to_vec(),
            role,
        }
    }

    /// A document-role batch (the default role of the audited provider API).
    #[must_use]
    pub fn documents(texts: &[String]) -> Self {
        Self::new(texts, EmbedRole::Document)
    }

    /// A single query under the query role.
    #[must_use]
    pub fn query(text: &str) -> Self {
        Self {
            texts: vec![text.to_string()],
            role: EmbedRole::Query,
        }
    }
}

/// A rerank request: one query against the candidate documents.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RerankRequest {
    /// The query text.
    pub query: String,
    /// The candidate documents, in caller order.
    pub documents: Vec<String>,
}

impl RerankRequest {
    /// Builds a rerank request.
    #[must_use]
    pub fn new(query: &str, documents: Vec<String>) -> Self {
        Self {
            query: query.to_string(),
            documents,
        }
    }
}

/// A completion request.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CompletionRequest {
    /// The prompt to complete from.
    pub prompt: String,
    /// Optional output budget in tokens (a token is accounted at four
    /// characters by the deterministic floor).
    pub max_tokens: Option<u32>,
}

impl CompletionRequest {
    /// Builds a request with no explicit budget.
    #[must_use]
    pub fn new(prompt: impl Into<String>) -> Self {
        Self {
            prompt: prompt.into(),
            max_tokens: None,
        }
    }

    /// Sets the output budget.
    #[must_use]
    pub fn with_max_tokens(mut self, max_tokens: u32) -> Self {
        self.max_tokens = Some(max_tokens);
        self
    }
}

/// One completion.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Completion {
    /// The produced text.
    pub text: String,
    /// Why the completion ended (`"stop"` or `"length"`).
    pub finish_reason: String,
}

/// An entity extraction request.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExtractionRequest {
    /// The text to extract entities from.
    pub text: String,
}

impl ExtractionRequest {
    /// Builds a request for `text`.
    #[must_use]
    pub fn new(text: impl Into<String>) -> Self {
        Self { text: text.into() }
    }
}

/// One extracted entity candidate.
#[derive(Debug, Clone, PartialEq)]
pub struct Entity {
    /// Normalised key (lowercased, the identity used for dedup).
    pub key: String,
    /// The surface form found in the text.
    pub label: String,
    /// Extraction confidence, as the extractor reported it.
    pub score: f64,
}

/// Embedding capability, provider-independent.
pub trait Embedder: Send + Sync {
    /// Which tier this provider belongs to.
    fn kind(&self) -> ProviderKind;
    /// Stable provider name reported in explanation traces.
    fn name(&self) -> String;
    /// Whether this provider can operate right now. Must be cheap and offline.
    fn is_available(&self) -> bool;
    /// Embeds every text of the request, in request order.
    fn embed(&self, request: &EmbedRequest) -> ProviderResult<Vec<Embedding>>;
}

/// Rerank capability, provider-independent.
pub trait Reranker: Send + Sync {
    /// Which tier this provider belongs to.
    fn kind(&self) -> ProviderKind;
    /// Stable provider name reported in explanation traces.
    fn name(&self) -> String;
    /// Whether this provider can operate right now. Must be cheap and offline.
    fn is_available(&self) -> bool;
    /// Scores the request's documents against its query.
    fn rerank(&self, request: &RerankRequest) -> ProviderResult<Vec<RerankScore>>;
}

/// Completion capability, provider-independent.
pub trait Completer: Send + Sync {
    /// Which tier this provider belongs to.
    fn kind(&self) -> ProviderKind;
    /// Stable provider name reported in explanation traces.
    fn name(&self) -> String;
    /// Whether this provider can operate right now. Must be cheap and offline.
    fn is_available(&self) -> bool;
    /// Produces a completion for the request.
    fn complete(&self, request: &CompletionRequest) -> ProviderResult<Completion>;
}

/// Entity extraction capability, provider-independent.
pub trait EntityExtractor: Send + Sync {
    /// Which tier this provider belongs to.
    fn kind(&self) -> ProviderKind;
    /// Stable provider name reported in explanation traces.
    fn name(&self) -> String;
    /// Whether this provider can operate right now. Must be cheap and offline.
    fn is_available(&self) -> bool;
    /// Extracts entity candidates from the request's text.
    fn extract(&self, request: &ExtractionRequest) -> ProviderResult<Vec<Entity>>;
}
