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
//! cache derived and disposable). The read path embeds on demand through the
//! existing provider seam and persists the result in the ADR-007 embedding
//! sidecar: [`LiveEmbeddingSource`] is the cold path (every row embedded
//! fresh), and [`PersistentEmbeddingSource`] — the composed default — wires
//! the versioned [`EmbeddingCache`] formats to disk next to the store (RZCS
//! snapshot + RZJC journal). A repeated identical search therefore serves the
//! cached corpus vectors with zero embedding computations; a record edit is
//! invalidated by a content fingerprint (no stale vectors), and a corrupt or
//! missing sidecar degrades to a recompute — the sidecar is derived and
//! disposable, so deleting it never loses canonical data. The query side is
//! served by [`CachedQueryEmbedder`], an in-memory cache of the query-role
//! embeddings, so a repeated identical search embeds nothing at all.
//!
//! A provider configuration the local-only guard refuses never composes: the
//! composition degrades to the keyword floor and the plan records
//! `no_semantic_provider` — the engine's contract is to never fail hard, and
//! the doctor surface is the place the refusal is reported loudly.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::Mutex;

use rhizoma_ai::{
    EmbedRequest as AiEmbedRequest, EmbedRole as AiEmbedRole, Embedder as AiEmbedder,
    LoopbackProvider, RerankRequest as AiRerankRequest, Reranker as AiReranker,
};
use rhizoma_domain::{CapabilityState, MemoryId, MemoryStatus, ProcessEnv, RhizomaSettings};
use rhizoma_retrieval::{
    Capabilities, EmbedRole, Embedder, Reranker, RetrievalError, RetrievalResult, VectorSource,
};
use rhizoma_storage::Store;
use rhizoma_vector::{CacheEntry, CacheOp, EmbeddingCache, VectorEntry, append_journal};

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
/// This is the cold path: every call re-embeds every row. The composed
/// default is [`PersistentEmbeddingSource`], which persists the same vectors
/// in the ADR-007 sidecar so a repeated identical search does not recompute;
/// this type stays the explicit "embed fresh" seam (and its tests pin the
/// cold-path contract).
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

/// The file-name suffix of the snapshot sidecar, appended to the store path.
const SIDECAR_SNAPSHOT_SUFFIX: &str = ".embeddings.rzcs";
/// The file-name suffix of the journal sidecar, appended to the store path.
const SIDECAR_JOURNAL_SUFFIX: &str = ".embeddings.rzjc";
/// The journal frame count at which the sidecar compacts into a fresh
/// snapshot and clears the journal (the journal is the crash-safe incremental
/// state between compactions).
const JOURNAL_COMPACT_THRESHOLD: usize = 64;
/// The bounded size of the in-memory query-embedding cache; the cache clears
/// as a whole when it would exceed the bound (a derived session cache, never
/// a store of record).
const QUERY_CACHE_MAX_ENTRIES: usize = 256;

/// The sidecar file paths derived from the canonical store path: the snapshot
/// and the journal sit next to the store file with an explicit suffix, so the
/// sidecar is local, derived and disposable (ADR-007) and deleting it never
/// touches canonical data.
fn sidecar_paths(store_path: &Path) -> (PathBuf, PathBuf) {
    let mut snapshot = store_path.as_os_str().to_os_string();
    snapshot.push(SIDECAR_SNAPSHOT_SUFFIX);
    let mut journal = store_path.as_os_str().to_os_string();
    journal.push(SIDECAR_JOURNAL_SUFFIX);
    (PathBuf::from(snapshot), PathBuf::from(journal))
}

/// Writes `bytes` to `path` atomically: a temporary file beside the target is
/// written first and renamed over it, so a crash never leaves a half-written
/// sidecar behind.
fn write_atomic(path: &Path, bytes: &[u8]) -> std::io::Result<()> {
    let mut temp = path.as_os_str().to_os_string();
    temp.push(".tmp");
    let temp_path = PathBuf::from(temp);
    std::fs::write(&temp_path, bytes)?;
    std::fs::rename(&temp_path, path)
}

/// The FNV-1a 64-bit digest of the content bytes, as 16 hex digits: the local
/// content fingerprint the cache invalidation keys on (no external hash crate;
/// a collision only ever costs one stale hit inside a disposable cache, and
/// the length is carried alongside to make accidental collisions implausible).
fn fnv1a_hex(bytes: &[u8]) -> String {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for byte in bytes {
        hash ^= u64::from(*byte);
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    format!("{hash:016x}")
}

/// The cache-entry provider tag: the embedding-function identity plus the
/// content fingerprint and length. A hit requires the tag to match exactly, so
/// a record edit, a provider/model change or a different embedding function
/// all miss and recompute — a stale embedding is never served.
fn cache_tag(identity: &str, content: &str) -> String {
    format!(
        "{identity}|fp:{}|len:{}",
        fnv1a_hex(content.as_bytes()),
        content.len()
    )
}

/// The in-memory sidecar state: the decoded cache, the journal bytes awaiting
/// persistence, the frame count and the sidecar paths.
struct CacheState {
    cache: EmbeddingCache,
    journal: Vec<u8>,
    journal_ops: usize,
    identity: String,
    snapshot_path: PathBuf,
    journal_path: PathBuf,
}

/// Loads the sidecar: the snapshot when it decodes, then the journal replayed
/// on top (the journal may carry operations newer than the snapshot after a
/// crash between the two writes). Every failure degrades silently — a corrupt
/// or missing sidecar is a recompute, never an error (ADR-007: derived and
/// disposable).
fn load_sidecar(snapshot_path: &Path, journal_path: &Path) -> EmbeddingCache {
    let mut cache = EmbeddingCache::new();
    if let Ok(bytes) = std::fs::read(snapshot_path) {
        if let Ok(decoded) = EmbeddingCache::decode_snapshot(&bytes) {
            cache = decoded;
        }
    }
    if let Ok(bytes) = std::fs::read(journal_path) {
        // A corrupt or truncated tail is dropped inside `apply_journal`,
        // keeping every committed frame; a malformed header or an unknown
        // version leaves the cache as it is (the snapshot, if any).
        let _ = cache.apply_journal(&bytes);
    }
    cache
}

/// Persists the cache after an update batch: the journal first (the
/// crash-safe incremental state), then a compacted snapshot once the journal
/// reaches the threshold. Every write is best effort: the sidecar is derived
/// and disposable, so a write failure never fails the search — it only skips
/// persistence for this batch.
fn persist(state: &mut CacheState) {
    let _ = write_atomic(&state.journal_path, &state.journal);
    if state.journal_ops < JOURNAL_COMPACT_THRESHOLD {
        return;
    }
    if let Ok(snapshot) = state.cache.encode_snapshot() {
        if write_atomic(&state.snapshot_path, &snapshot).is_ok() {
            state.journal.clear();
            state.journal_ops = 0;
            let _ = write_atomic(&state.journal_path, &[]);
        }
    }
}

/// The persistent read-path vector source: the ADR-007 embedding sidecar
/// (versioned RZCS snapshot + RZJC journal, derived and disposable) wired to
/// disk next to the canonical store, so a repeated identical search serves the
/// cached corpus vectors with zero embedding computations.
///
/// Invalidation is by content fingerprint: every cache entry carries the
/// embedding-function identity plus an FNV-1a digest of the record content it
/// was embedded from, so an edited record, a purged-and-reused id or a changed
/// provider/model all miss and recompute — a stale embedding is never served.
/// A corrupt or missing sidecar degrades to a recompute and never surfaces an
/// error to the caller; deleting the sidecar files never loses canonical data
/// (the sidecar is derived, the store is the record).
///
/// The embedder is the retrieval crate's [`Embedder`] port, not a concrete
/// provider: the miss path embeds through the same seam the query side uses
/// and a cardinality mismatch is observable (usage-telemetry F3
/// R2-002/R3-001).
pub struct PersistentEmbeddingSource {
    store: Arc<Store>,
    embedder: Arc<dyn Embedder>,
    state: Mutex<CacheState>,
}

impl std::fmt::Debug for PersistentEmbeddingSource {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PersistentEmbeddingSource")
            .field("embedder", &self.embedder.name())
            .finish_non_exhaustive()
    }
}

impl PersistentEmbeddingSource {
    /// Opens the sidecar next to the canonical store, keyed by the embedder's
    /// reported name, and loads whatever persisted state decodes.
    #[must_use]
    pub fn open(store: Arc<Store>, embedder: Arc<dyn Embedder>) -> Self {
        let identity = embedder.name();
        Self::open_with_identity(store, embedder, identity)
    }

    /// Opens the sidecar next to the canonical store under an explicit
    /// embedding-function identity (the composition passes the provider's
    /// `embed_fingerprint`, so a model or endpoint change invalidates the
    /// cache even when the reported name stays the same).
    #[must_use]
    pub fn open_with_identity(
        store: Arc<Store>,
        embedder: Arc<dyn Embedder>,
        identity: String,
    ) -> Self {
        let (snapshot_path, journal_path) = sidecar_paths(store.path());
        let cache = load_sidecar(&snapshot_path, &journal_path);
        Self {
            store,
            embedder,
            state: Mutex::new(CacheState {
                cache,
                journal: Vec::new(),
                journal_ops: 0,
                identity,
                snapshot_path,
                journal_path,
            }),
        }
    }
}

impl VectorSource for PersistentEmbeddingSource {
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
        let mut state = self.state.lock().unwrap_or_else(|error| error.into_inner());
        let mut vectors: Vec<Option<Vec<f32>>> = vec![None; rows.len()];
        let mut misses: Vec<usize> = Vec::new();
        for (index, (id, content)) in rows.iter().enumerate() {
            let tag = cache_tag(&state.identity, content);
            match state.cache.get(id) {
                Some(entry) if entry.provider == tag => vectors[index] = Some(entry.vector.clone()),
                _ => misses.push(index),
            }
        }
        if !misses.is_empty() {
            let texts: Vec<String> = misses.iter().map(|index| rows[*index].1.clone()).collect();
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
            for (slot, embedding) in misses.iter().zip(embeddings) {
                let (id, content) = &rows[*slot];
                let entry =
                    CacheEntry::new(id.clone(), cache_tag(&state.identity, content), embedding)
                        .map_err(|_| {
                            RetrievalError::VectorFailed(
                                "the provider returned an invalid embedding vector".to_string(),
                            )
                        })?;
                vectors[*slot] = Some(entry.vector.clone());
                state.cache.insert(entry.clone());
                append_journal(&mut state.journal, &CacheOp::Put(entry)).map_err(|_| {
                    RetrievalError::VectorFailed(
                        "the cache journal could not encode the entry".to_string(),
                    )
                })?;
                state.journal_ops += 1;
            }
            persist(&mut state);
        }
        let mut entries = Vec::with_capacity(rows.len());
        for ((id, _), vector) in rows.into_iter().zip(vectors) {
            let vector = vector.ok_or_else(|| {
                RetrievalError::VectorFailed("every requested row resolved to a vector".to_string())
            })?;
            entries.push(VectorEntry::new(id, vector).map_err(|_| {
                RetrievalError::VectorFailed(
                    "the provider returned an invalid embedding vector".to_string(),
                )
            })?);
        }
        Ok(entries)
    }
}

/// The in-memory query-embedding cache: the query-role embeddings of the
/// session, so a repeated identical search does not re-embed the query either
/// (the corpus side is the persistent [`PersistentEmbeddingSource`]). The
/// document role passes through untouched — corpus vectors belong to the
/// sidecar, never to this session cache — and the cache is bounded and
/// disposable: it clears as a whole when it would exceed
/// [`QUERY_CACHE_MAX_ENTRIES`].
pub struct CachedQueryEmbedder {
    inner: Arc<dyn Embedder>,
    cache: Mutex<HashMap<String, Vec<f32>>>,
}

impl std::fmt::Debug for CachedQueryEmbedder {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CachedQueryEmbedder")
            .field("embedder", &self.inner.name())
            .finish_non_exhaustive()
    }
}

impl CachedQueryEmbedder {
    /// Wraps the embedder with the session query cache.
    #[must_use]
    pub fn new(inner: Arc<dyn Embedder>) -> Self {
        Self {
            inner,
            cache: Mutex::new(HashMap::new()),
        }
    }
}

impl Embedder for CachedQueryEmbedder {
    fn embed(&self, texts: &[String], role: EmbedRole) -> RetrievalResult<Vec<Vec<f32>>> {
        if role != EmbedRole::Query {
            return self.inner.embed(texts, role);
        }
        let mut cache = self.cache.lock().unwrap_or_else(|error| error.into_inner());
        let mut results: Vec<Option<Vec<f32>>> = vec![None; texts.len()];
        let mut misses: Vec<usize> = Vec::new();
        for (index, text) in texts.iter().enumerate() {
            match cache.get(text) {
                Some(vector) => results[index] = Some(vector.clone()),
                None => misses.push(index),
            }
        }
        if !misses.is_empty() {
            let miss_texts: Vec<String> =
                misses.iter().map(|index| texts[*index].clone()).collect();
            let vectors = self.inner.embed(&miss_texts, role)?;
            if vectors.len() != miss_texts.len() {
                return Err(RetrievalError::EmbedderFailed(format!(
                    "the embed provider returned a cardinality mismatch: expected {} vectors, got {}",
                    miss_texts.len(),
                    vectors.len()
                )));
            }
            if cache.len() + misses.len() > QUERY_CACHE_MAX_ENTRIES {
                cache.clear();
            }
            for (slot, vector) in misses.iter().zip(vectors) {
                cache.insert(texts[*slot].clone(), vector.clone());
                results[*slot] = Some(vector);
            }
        }
        Ok(results
            .into_iter()
            .map(|vector| vector.expect("every requested slot resolved to a vector"))
            .collect())
    }

    fn name(&self) -> String {
        self.inner.name()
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
    // The cache identity is the provider's embedding fingerprint (endpoint +
    // model), so a model or endpoint change invalidates the sidecar even when
    // the reported provider name stays the same.
    let identity = provider.embed_fingerprint();
    let embedder: Arc<dyn Embedder> = Arc::new(CachedQueryEmbedder::new(Arc::new(
        LoopbackEmbedderAdapter::new(Arc::clone(&provider)),
    )));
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
        vectors: Some(Arc::new(PersistentEmbeddingSource::open_with_identity(
            Arc::clone(&store),
            Arc::clone(&embedder),
            identity,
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
