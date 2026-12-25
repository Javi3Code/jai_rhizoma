//! The retrieval provider composition from the resolved settings
//! (usage-telemetry F3, spec S2): the composition boundary that decides
//! whether a search engages a semantic provider or stays on the audited
//! keyword floor.
//!
//! Before this seam `AppState::open` always composed
//! [`RetrievalProviders::keyword_only`], so the plan selector took `R0`
//! (`no_semantic_provider`) on every search even when the settings named a
//! reachable loopback embed endpoint — the degraded flag hid whether the local
//! model was used at all. The gate here is the resolved settings themselves:
//! `resolve_settings` already folds the `RHIZOMA_*` > `JAI_CTX_*` > `NAN_*`
//! environment chain into [`RhizomaSettings`], so a `Some` endpoint value is
//! the operator's explicit configuration; nothing configures the provider by
//! default and the audited keyword floor ("no provider and no network") is
//! preserved byte for byte.
//!
//! The semantic path over the canonical store needs corpus vectors, and the
//! canonical store holds none (the import classifies the Engram embeddings
//! sidecar as `cache_not_canonical` and skips it; ADR-007 keeps the embedding
//! cache derived and disposable). Rather than inventing a vector store, the
//! read path embeds on demand through the existing provider seam:
//! [`LiveEmbeddingSource`] reads the candidate contents from the canonical
//! store and embeds them through the same [`LoopbackProvider`] the query side
//! uses. Every search therefore embeds its own candidate pool fresh (no stale
//! vectors after a record edit); a persistent sidecar is the audited direction
//! but is deliberately not faked here.
//!
//! A provider configuration the local-only guard refuses never composes: the
//! composition degrades to the keyword floor and the plan records
//! `no_semantic_provider` — the engine's contract is to never fail hard, and
//! the doctor surface is the place the refusal is reported loudly.

use std::sync::Arc;

use rhizoma_ai::{
    EmbedRequest as AiEmbedRequest, EmbedRole as AiEmbedRole, Embedder as AiEmbedder,
    LoopbackProvider, RerankRequest as AiRerankRequest, Reranker as AiReranker,
};
use rhizoma_domain::{CapabilityState, MemoryId, MemoryStatus, ProcessEnv, RhizomaSettings};
use rhizoma_retrieval::{
    Capabilities, EmbedRole, Embedder, Reranker, RetrievalError, RetrievalResult, VectorSource,
};
use rhizoma_storage::Store;
use rhizoma_vector::VectorEntry;

use crate::state::{RetrievalProviders, StoreRecordProvider};

/// Adapter of the loopback AI provider onto the retrieval crate's
/// [`Embedder`] port: the role mapping (`Query`/`Document`) is one to one and
/// a provider refusal becomes the closed [`RetrievalError::EmbedderFailed`].
#[derive(Debug, Clone)]
pub struct LoopbackEmbedderAdapter {
    provider: Arc<LoopbackProvider>,
}

impl LoopbackEmbedderAdapter {
    /// Builds the adapter over a composed loopback provider.
    #[must_use]
    pub fn new(provider: Arc<LoopbackProvider>) -> Self {
        Self { provider }
    }
}

impl Embedder for LoopbackEmbedderAdapter {
    fn embed(&self, texts: &[String], role: EmbedRole) -> RetrievalResult<Vec<Vec<f32>>> {
        let role = match role {
            EmbedRole::Query => AiEmbedRole::Query,
            EmbedRole::Document => AiEmbedRole::Document,
        };
        let embeddings = self
            .provider
            .embed(&AiEmbedRequest::new(texts, role))
            .map_err(|error| RetrievalError::EmbedderFailed(error.to_string()))?;
        // The port contract is one vector per requested text: a cardinality
        // mismatch refuses loudly as the typed embed failure instead of
        // dropping trailing vectors silently (usage-telemetry F3
        // R2-002/R3-001).
        if embeddings.len() != texts.len() {
            return Err(RetrievalError::EmbedderFailed(format!(
                "the embed provider returned a cardinality mismatch: expected {} vectors, got {}",
                texts.len(),
                embeddings.len()
            )));
        }
        Ok(embeddings
            .into_iter()
            .map(|embedding| embedding.values().to_vec())
            .collect())
    }

    fn name(&self) -> String {
        self.provider.name()
    }
}

/// Adapter of the loopback AI provider onto the retrieval crate's
/// [`Reranker`] port: the scores come back aligned with the request's
/// documents (the provider sorts them by document index) and a refusal
/// becomes the closed [`RetrievalError::RerankerFailed`].
#[derive(Debug, Clone)]
pub struct LoopbackRerankerAdapter {
    provider: Arc<LoopbackProvider>,
}

impl LoopbackRerankerAdapter {
    /// Builds the adapter over a composed loopback provider.
    #[must_use]
    pub fn new(provider: Arc<LoopbackProvider>) -> Self {
        Self { provider }
    }
}

impl Reranker for LoopbackRerankerAdapter {
    fn rerank(&self, query: &str, documents: &[String]) -> RetrievalResult<Vec<f64>> {
        let scores = self
            .provider
            .rerank(&AiRerankRequest::new(query, documents.to_vec()))
            .map_err(|error| RetrievalError::RerankerFailed(error.to_string()))?;
        Ok(scores.into_iter().map(|score| score.score).collect())
    }

    fn name(&self) -> String {
        self.provider.name()
    }
}

/// The read-path vector source: the corpus vectors the semantic strategy
/// scans, embedded on demand through the provider seam over the canonical
/// store.
///
/// The canonical store holds no embedding vectors (the imported Engram
/// embeddings sidecar is classified `cache_not_canonical` and skipped, and
/// ADR-007 keeps any cache derived and disposable), so a search embeds its own
/// candidate pool fresh through the same provider the query side uses: no
/// invented vectors, no stale vectors after a record edit, and no new engine.
/// A record that is purged or carries no content contributes no vector (the
/// engine simply scores it through the lexical path).
///
/// The embedder is the retrieval crate's [`Embedder`] port, not a concrete
/// provider, so the source embeds through the same seam the query side uses
/// and a cardinality mismatch is observable (usage-telemetry F3
/// R2-002/R3-001).
#[derive(Clone)]
pub struct LiveEmbeddingSource {
    store: Arc<Store>,
    embedder: Arc<dyn Embedder>,
}

impl std::fmt::Debug for LiveEmbeddingSource {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("LiveEmbeddingSource")
            .field("embedder", &self.embedder.name())
            .finish_non_exhaustive()
    }
}

impl LiveEmbeddingSource {
    /// Builds the read-path source over the canonical store and the embedder
    /// port it embeds through.
    #[must_use]
    pub fn new(store: Arc<Store>, embedder: Arc<dyn Embedder>) -> Self {
        Self { store, embedder }
    }
}

impl VectorSource for LiveEmbeddingSource {
    fn vectors(&self, ids: &[MemoryId]) -> RetrievalResult<Vec<VectorEntry>> {
        let mut rows: Vec<(MemoryId, String)> = Vec::with_capacity(ids.len());
        for id in ids {
            let record = self
                .store
                .get(id, None)
                .map_err(|error| RetrievalError::SourceFailed(error.to_string()))?;
            if let Some(record) = record.filter(|record| {
                record.status != MemoryStatus::Purged && !record.content.trim().is_empty()
            }) {
                rows.push((id.clone(), record.content));
            }
        }
        if rows.is_empty() {
            return Ok(Vec::new());
        }
        let texts: Vec<String> = rows.iter().map(|(_, content)| content.clone()).collect();
        let embeddings = self.embedder.embed(&texts, EmbedRole::Document)?;
        // One vector per row, aligned by position: a cardinality mismatch
        // refuses loudly as the typed embed failure instead of silently
        // dropping the trailing vectors (usage-telemetry F3
        // R2-002/R3-001).
        if embeddings.len() != texts.len() {
            return Err(RetrievalError::EmbedderFailed(format!(
                "the embed provider returned a cardinality mismatch: expected {} vectors, got {}",
                texts.len(),
                embeddings.len()
            )));
        }
        let mut entries = Vec::with_capacity(rows.len());
        for ((id, _), embedding) in rows.into_iter().zip(embeddings) {
            entries.push(VectorEntry::new(id, embedding).map_err(|_| {
                RetrievalError::VectorFailed(
                    "the provider returned an invalid embedding vector".to_string(),
                )
            })?);
        }
        Ok(entries)
    }
}

/// Composes the retrieval providers over the canonical store from the resolved
/// settings (usage-telemetry F3).
///
/// * With a configured embed endpoint (the settings document or its folded
///   environment chain) the composition wires the loopback embed provider, a
///   rerank provider when a rerank endpoint is configured too, and the
///   read-path vector source, and the capability snapshot reports the semantic
///   capability so the plan selector never takes `R0`.
/// * Without a configured endpoint, or with a configuration the local-only
///   guard refuses at construction, the audited keyword floor stays: no
///   provider, no network, and the plan records `no_semantic_provider`.
#[must_use]
pub fn compose_retrieval_providers(
    store: Arc<Store>,
    settings: &RhizomaSettings,
) -> RetrievalProviders {
    let embed_configured = settings
        .embed_base_url
        .as_deref()
        .map(str::trim)
        .is_some_and(|value| !value.is_empty());
    if !embed_configured {
        return RetrievalProviders::keyword_only(store);
    }
    // A refused configuration (the local-only guard, a malformed numeric knob)
    // degrades to the keyword floor: the engine never fails hard and the plan
    // records the closed reason; the doctor surface reports the refusal loudly.
    let Ok(provider) = LoopbackProvider::from_settings(settings, &ProcessEnv) else {
        return RetrievalProviders::keyword_only(store);
    };
    let provider = Arc::new(provider);
    let embedder: Arc<dyn Embedder> = Arc::new(LoopbackEmbedderAdapter::new(Arc::clone(&provider)));
    let rerank_configured = settings
        .rerank_base_url
        .as_deref()
        .map(str::trim)
        .is_some_and(|value| !value.is_empty());
    let reranker: Option<Arc<dyn Reranker>> =
        if rerank_configured && provider.config().rerank_is_available() {
            Some(Arc::new(LoopbackRerankerAdapter::new(Arc::clone(
                &provider,
            ))))
        } else {
            None
        };
    let reranker_state = if reranker.is_some() {
        CapabilityState::Available
    } else {
        CapabilityState::Unavailable
    };
    RetrievalProviders {
        records: Arc::new(StoreRecordProvider::new(Arc::clone(&store))),
        embedder: Some(Arc::clone(&embedder)),
        reranker,
        vectors: Some(Arc::new(LiveEmbeddingSource::new(
            Arc::clone(&store),
            Arc::clone(&embedder),
        )) as Arc<dyn VectorSource>),
        graph: None,
        capabilities: Capabilities {
            embedder: CapabilityState::Available,
            reranker: reranker_state,
            graph: CapabilityState::Unavailable,
            vectors: CapabilityState::Available,
            temporal_fields: CapabilityState::Unavailable,
        },
    }
}
