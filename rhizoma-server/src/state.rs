//! The composition root: wires the canonical store, the memory engine, the
//! retrieval providers, the context assembler, the resolved settings, the
//! observability handle and an injectable clock into one shared [`AppState`].
//!
//! ADR-003 rule 4: the transport holds no logic. Everything the surfaces need
//! is composed once here and reached through the service layer.

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::Arc;

use rhizoma_ai::{
    EmbedRequest as AiEmbedRequest, EmbedRole as AiEmbedRole, Embedder as AiEmbedder,
    LocalHashEmbedder,
};
use rhizoma_context::{
    ContextBundle, ContextItem, HeuristicTokenCounter, PackConfig, TokenBudget, UsageEmission,
    build_context_with, build_context_with_usage_and_config, item_token_share,
};
use rhizoma_domain::{
    AgentId, Clock, MemoryId, MemoryRecord, MemoryStatus, RhizomaSettings, SystemClock, Timestamp,
};
use rhizoma_memory::MemoryEngine;
use rhizoma_observability::{
    Event, Level, MetricsRegistry, NoopSink, ObservabilityConfig, Observer, ObserverHandle,
    UsageLedger,
};
use rhizoma_retrieval::{
    Candidate, CandidateRequest, Capabilities, Embedder, GraphProvider, RecordProvider, RecordSet,
    Reranker, RetrievalError, RetrievalResult, Retriever, RulePlanSelector, VectorSource,
};
use rhizoma_storage::{Store, StoreConfig};
use rhizoma_vector::{VectorEntry, exact_scan};

use crate::config::{ServerConfig, UsageLedgerSettings};
use crate::error::ServerError;
use crate::gaia::GaiaRuntime;
use crate::multi_agent::MultiAgentService;

/// The in-memory record provider: builds the deterministic [`RecordSet`] from
/// the canonical store on each request and delegates the candidate selection
/// to it (ADR-003 rule 2: retrieval never depends on storage).
pub struct StoreRecordProvider {
    store: Arc<Store>,
    visible: fn(&MemoryRecord) -> bool,
}

impl StoreRecordProvider {
    /// Model-safe adapter over the canonical store.
    pub fn new(store: Arc<Store>) -> Self {
        Self {
            store,
            visible: is_searchable,
        }
    }
}

impl RecordProvider for StoreRecordProvider {
    fn candidates(&self, request: &CandidateRequest) -> RetrievalResult<Vec<Candidate>> {
        let records = self
            .store
            .lexical_candidates((request.features.n_terms != 0).then_some(request.query.as_str()))
            .map_err(|error| RetrievalError::SourceFailed(error.to_string()))?;
        let candidates: Vec<Candidate> = records
            .iter()
            .filter(|record| (self.visible)(record))
            .map(candidate_from_record)
            .collect();
        let set = RecordSet::new(candidates);
        <RecordSet as RecordProvider>::candidates(&set, request)
    }
}

/// Whether one canonical record belongs to the active read paths.
///
/// The audited Python local store hard-deletes the row on undo
/// (`local_store.LocalStore.delete`), so a `Purged` record is absent from
/// every active read (`search`, `search_with`, `find_related`,
/// `build_context`, episode lists, graph, stats and the export view). The
/// canonical bi-temporal history keeps the closing version for the timeline,
/// provenance, contradictions and as-of queries; a `Superseded` record stays
/// visible there too (the audited `InvalidationStage` scores an invalidated
/// memory `0.0` instead of deleting it).
pub(crate) fn is_active_record(record: &MemoryRecord) -> bool {
    record.status != MemoryStatus::Purged
}

/// Quarantine remains visible to reviewers in Studio, not to retrieval models.
pub(crate) fn is_searchable(record: &MemoryRecord) -> bool {
    is_active_record(record) && record.status != MemoryStatus::Quarantined
}

/// The deterministic candidate projection of one canonical record: the display
/// title, the indexed entities and the record-time instants. Real data only;
/// the canonical record carries no separate title field.
pub(crate) fn candidate_from_record(record: &MemoryRecord) -> Candidate {
    let entities = record
        .entities
        .iter()
        .map(|entity| entity.as_str().to_string())
        .collect();
    Candidate::new(record.id.clone(), record.content.clone(), record.kind)
        .with_title(display_title(&record.content))
        .with_entities(entities)
        .with_instants(record.created_at, record.updated_at)
}

/// An explicit candidate pool supplied by the caller (the `keyword_results`
/// argument of `smart_search`): the deterministic record-set ordering and
/// lexical scoring of [`RecordSet`], over exactly the rows the caller gave.
///
/// The caller rows carry no canonical kind; each row adopts the kind the plan
/// narrows to (or the episodic default when the plan does not narrow), so a
/// query cue that selects a kind-specific strategy never silently drops a row
/// the caller supplied.
pub struct RowPoolProvider {
    rows: Vec<Candidate>,
}

impl RowPoolProvider {
    /// Builds the provider over an explicit candidate list.
    pub fn new(rows: Vec<Candidate>) -> Self {
        Self { rows }
    }
}

impl RecordProvider for RowPoolProvider {
    fn candidates(&self, request: &CandidateRequest) -> RetrievalResult<Vec<Candidate>> {
        let kind = request
            .kinds
            .first()
            .copied()
            .unwrap_or(rhizoma_domain::MemoryKind::Episodic);
        let rows: Vec<Candidate> = self
            .rows
            .iter()
            .cloned()
            .map(|mut candidate| {
                candidate.kind = kind;
                candidate
            })
            .collect();
        let set = RecordSet::new(rows);
        <RecordSet as RecordProvider>::candidates(&set, request)
    }
}

/// The closed vocabulary of the `find_related` empty/degraded reasons, the
/// audited `SmartRetrieval.RELATED_REASONS` names verbatim. A reason outside
/// this set would make the diagnostic unqueryable, so the enum is the only way
/// to report why an empty neighbourhood came back.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, serde::Serialize)]
#[serde(rename_all = "snake_case")]
pub enum RelatedDegradedReason {
    /// The observation content could not be resolved.
    ContentUnresolved,
    /// A keyword-only provider cannot rank a semantic neighbourhood.
    KeywordProvider,
    /// No candidate row was supplied or resolved.
    NoCandidates,
    /// Every candidate row carried empty content.
    NoCorpusContent,
    /// The target text produced no embedding.
    EmptyTargetEmbedding,
    /// The corpus produced no embedding at all.
    EmptyCorpusEmbedding,
    /// Every candidate was the observation itself.
    OnlySelf,
    /// A provider or similarity call failed.
    ProviderError,
    /// The caller requested zero results.
    TopKZero,
}

impl RelatedDegradedReason {
    /// Every closed reason, in the audited declaration order.
    pub const ALL: [Self; 9] = [
        Self::ContentUnresolved,
        Self::KeywordProvider,
        Self::NoCandidates,
        Self::NoCorpusContent,
        Self::EmptyTargetEmbedding,
        Self::EmptyCorpusEmbedding,
        Self::OnlySelf,
        Self::ProviderError,
        Self::TopKZero,
    ];

    /// Closed serialized name (the audited Python string).
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::ContentUnresolved => "content_unresolved",
            Self::KeywordProvider => "keyword_provider",
            Self::NoCandidates => "no_candidates",
            Self::NoCorpusContent => "no_corpus_content",
            Self::EmptyTargetEmbedding => "empty_target_embedding",
            Self::EmptyCorpusEmbedding => "empty_corpus_embedding",
            Self::OnlySelf => "only_self",
            Self::ProviderError => "provider_error",
            Self::TopKZero => "top_k_zero",
        }
    }
}

/// One candidate row of a semantic neighbourhood request.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NeighbourCandidate {
    /// Stable record identifier.
    pub id: MemoryId,
    /// Display title exposed on the frozen row.
    pub title: String,
    /// Canonical text content the embedding is computed from.
    pub content: String,
}

/// One scored neighbour: a corpus row's id with its cosine similarity.
#[derive(Debug, Clone, PartialEq)]
pub struct NeighbourScore {
    /// Stable record identifier.
    pub id: MemoryId,
    /// Cosine similarity against the target, in `[-1, 1]`.
    pub similarity: f64,
}

/// The typed seam of the `find_related` semantic neighbourhood: embeds the
/// target and the corpus, scans them deterministically and returns at most
/// `top_k` neighbours ordered by similarity descending (ties by id ascending),
/// excluding `exclude` (the observation itself).
///
/// A missing port is the documented keyword/degraded path
/// ([`RelatedDegradedReason::KeywordProvider`]); an injected port is a real
/// implementation, never a simulation returning invented rows.
pub trait SimilarityPort: Send + Sync {
    /// The deterministic neighbourhood ranking over `corpus`.
    ///
    /// # Errors
    ///
    /// Returns a closed [`RelatedDegradedReason`] when nothing can be ranked.
    fn neighbourhood(
        &self,
        target: &str,
        corpus: &[NeighbourCandidate],
        exclude: Option<&MemoryId>,
        top_k: usize,
    ) -> Result<Vec<NeighbourScore>, RelatedDegradedReason>;
}

/// The default similarity port: the deterministic offline floor of
/// `rhizoma-ai` ([`LocalHashEmbedder`]), scanned with `rhizoma-vector`'s exact
/// cosine scan ([`exact_scan`]). No model, no network, no I/O, no randomness:
/// the same target and corpus produce the same bytes on every run.
///
/// An empty (zero-norm) embedding is not an embedding: it reports the audited
/// `empty_target_embedding` / `empty_corpus_embedding` reason instead of
/// inventing zero-similarity neighbours.
#[derive(Debug, Clone, Copy, Default)]
pub struct LocalHashSimilarity;

impl LocalHashSimilarity {
    /// Builds the deterministic default port.
    #[must_use]
    pub fn new() -> Self {
        Self
    }
}

/// Whether an embedding carries no signal: empty or the all-zero vector the
/// hashing floor yields for tokenless text.
fn is_empty_embedding(values: &[f32]) -> bool {
    values.is_empty() || values.iter().all(|value| *value == 0.0)
}

fn embed_local(
    texts: &[String],
    role: AiEmbedRole,
) -> Result<Vec<Vec<f32>>, RelatedDegradedReason> {
    let embedder = LocalHashEmbedder::new();
    let embeddings = embedder
        .embed(&AiEmbedRequest::new(texts, role))
        .map_err(|_| RelatedDegradedReason::ProviderError)?;
    Ok(embeddings
        .into_iter()
        .map(|embedding| embedding.values().to_vec())
        .collect())
}

impl SimilarityPort for LocalHashSimilarity {
    fn neighbourhood(
        &self,
        target: &str,
        corpus: &[NeighbourCandidate],
        exclude: Option<&MemoryId>,
        top_k: usize,
    ) -> Result<Vec<NeighbourScore>, RelatedDegradedReason> {
        if top_k == 0 {
            return Err(RelatedDegradedReason::TopKZero);
        }
        if corpus.is_empty() {
            return Err(RelatedDegradedReason::NoCandidates);
        }
        if !corpus.iter().any(|row| !row.content.is_empty()) {
            return Err(RelatedDegradedReason::NoCorpusContent);
        }
        let target_vectors = embed_local(&[target.to_string()], AiEmbedRole::Query)?;
        let Some(target_vector) = target_vectors.first() else {
            return Err(RelatedDegradedReason::EmptyTargetEmbedding);
        };
        if is_empty_embedding(target_vector) {
            return Err(RelatedDegradedReason::EmptyTargetEmbedding);
        }
        let contents: Vec<String> = corpus.iter().map(|row| row.content.clone()).collect();
        let corpus_vectors = embed_local(&contents, AiEmbedRole::Document)?;
        if corpus_vectors.len() != corpus.len()
            || corpus_vectors
                .iter()
                .all(|vector| is_empty_embedding(vector))
        {
            return Err(RelatedDegradedReason::EmptyCorpusEmbedding);
        }
        let mut entries: Vec<VectorEntry> = Vec::with_capacity(corpus.len());
        for (row, vector) in corpus.iter().zip(corpus_vectors) {
            if exclude == Some(&row.id) {
                continue;
            }
            let entry = VectorEntry::new(row.id.clone(), vector)
                .map_err(|_| RelatedDegradedReason::ProviderError)?;
            entries.push(entry);
        }
        if entries.is_empty() {
            return Err(RelatedDegradedReason::OnlySelf);
        }
        let scanned = exact_scan(target_vector, &entries, top_k)
            .map_err(|_| RelatedDegradedReason::ProviderError)?;
        if scanned.is_empty() {
            return Err(RelatedDegradedReason::OnlySelf);
        }
        Ok(scanned
            .into_iter()
            .map(|hit| NeighbourScore {
                id: hit.id,
                similarity: f64::from(hit.score),
            })
            .collect())
    }
}

/// The injected retrieval providers plus the capability snapshot the plan is
/// decided on. The default composition is the keyword floor: the record set
/// adapter and no embedder, reranker, vector source or graph provider.
pub struct RetrievalProviders {
    /// The only data source of the retrieval engine.
    pub records: Arc<dyn RecordProvider>,
    /// Optional embedding provider.
    pub embedder: Option<Arc<dyn Embedder>>,
    /// Optional rerank provider.
    pub reranker: Option<Arc<dyn Reranker>>,
    /// Optional vector sidecar source.
    pub vectors: Option<Arc<dyn VectorSource>>,
    /// Optional graph provider.
    pub graph: Option<Arc<dyn GraphProvider>>,
    /// Capability snapshot the plan is decided on.
    pub capabilities: Capabilities,
}

impl RetrievalProviders {
    /// The default keyword floor over the canonical store.
    pub fn keyword_only(store: Arc<Store>) -> Self {
        Self {
            // The original local keyword path includes reversible closures
            // for validity annotation. Expanded search supplies its own pool.
            records: Arc::new(StoreRecordProvider {
                store,
                visible: is_active_record,
            }),
            embedder: None,
            reranker: None,
            vectors: None,
            graph: None,
            capabilities: Capabilities::keyword_only(),
        }
    }
}

/// The context builder of the composition root: packs ranked hits or items
/// through the shipped token-budgeted assembler and reports the same per-item
/// token shares the packing charged.
#[derive(Default)]
pub struct ContextAssembler {
    config: PackConfig,
}

impl ContextAssembler {
    /// Builds the assembler with an explicit packing configuration.
    pub fn new(config: PackConfig) -> Self {
        Self { config }
    }

    /// Packs ranked retrieval hits under `max_tokens`.
    pub fn from_hits(
        &self,
        hits: &[rhizoma_retrieval::SearchHit],
        max_tokens: usize,
    ) -> ContextBundle {
        let items: Vec<ContextItem> = hits.iter().map(ContextItem::from_hit).collect();
        self.from_items(&items, max_tokens)
    }

    /// Packs explicit context items under `max_tokens`.
    pub fn from_items(&self, items: &[ContextItem], max_tokens: usize) -> ContextBundle {
        build_context_with(
            items,
            TokenBudget::new(max_tokens),
            &HeuristicTokenCounter,
            &self.config,
        )
    }

    /// Packs ranked retrieval hits under `max_tokens` and records one usage
    /// event through the emission handle (usage-telemetry T3b): with `Some`
    /// the assembled packet appends one best-effort usage record (kind
    /// `context`, digest only) through the shipped usage seam; with `None`
    /// the call is identical to [`from_hits`](Self::from_hits). The emission
    /// seam packs with this assembler's own counter and packing config
    /// (advisory R3-001): a configured assembler never silently falls back
    /// to the shipped defaults on the usage path.
    pub fn from_hits_with_usage(
        &self,
        hits: &[rhizoma_retrieval::SearchHit],
        max_tokens: usize,
        usage: Option<&UsageEmission>,
    ) -> ContextBundle {
        let items: Vec<ContextItem> = hits.iter().map(ContextItem::from_hit).collect();
        self.from_items_with_usage(&items, max_tokens, usage)
    }

    /// Packs explicit context items under `max_tokens` and records one usage
    /// event through the emission handle (usage-telemetry T3b): the emission
    /// counterpart of [`from_items`](Self::from_items), packing with this
    /// assembler's own packing config (advisory R3-001) so the usage path
    /// never diverges from the plain path.
    pub fn from_items_with_usage(
        &self,
        items: &[ContextItem],
        max_tokens: usize,
        usage: Option<&UsageEmission>,
    ) -> ContextBundle {
        build_context_with_usage_and_config(
            items,
            TokenBudget::new(max_tokens),
            &HeuristicTokenCounter,
            &self.config,
            usage,
        )
    }

    /// The token cost the packing charges for one item's rendered section.
    pub fn item_share(&self, item: &ContextItem) -> usize {
        item_token_share(item, self.config.include_ids, &HeuristicTokenCounter)
    }
}

/// The explicit parts [`AppState::compose`] wires into one composition root.
pub struct AppParts {
    /// The already-open canonical store.
    pub store: Arc<Store>,
    /// The resolved settings snapshot.
    pub settings: RhizomaSettings,
    /// The injected clock.
    pub clock: Arc<dyn Clock>,
    /// The observability handle (redaction by construction).
    pub observer: ObserverHandle,
    /// The injected retrieval providers.
    pub providers: RetrievalProviders,
    /// The local agent identity the loopback server acts as.
    pub local_agent: AgentId,
    /// The backups directory listed by the backups readout.
    pub backups_dir: PathBuf,
}

/// The composition root shared by every surface (HTTP, and later MCP/CLI).
pub struct AppState {
    store: Arc<Store>,
    engine: MemoryEngine,
    settings: RhizomaSettings,
    clock: Arc<dyn Clock>,
    observer: ObserverHandle,
    metrics: Arc<MetricsRegistry>,
    providers: RetrievalProviders,
    selector: RulePlanSelector,
    context: ContextAssembler,
    similarity: Option<Arc<dyn SimilarityPort>>,
    local_agent: AgentId,
    backups_dir: PathBuf,
    /// The composed Gaia caretaker runtime, when the session configures one.
    pub(crate) gaia_runtime: Option<GaiaRuntime>,
    /// The host usage ledger (usage-telemetry T3b), when the host
    /// configuration approved the opt-in with a path; `None` keeps every
    /// emission path untouched.
    usage_ledger: Option<Arc<UsageLedger>>,
}

impl AppState {
    /// Opens the canonical store named by `config` and composes every service
    /// with the typed defaults (system clock, no-op event sink) and the
    /// retrieval providers the resolved settings configure: a configured embed
    /// endpoint engages the semantic providers (usage-telemetry F3), an
    /// unconfigured one keeps the audited keyword floor — and so does a
    /// configured-but-refused endpoint (the construction-boundary local-only
    /// guard or a malformed numeric knob): the composition degrades to the
    /// keyword floor, the plan records `no_semantic_provider`, and the doctor
    /// surface is where the refusal is reported loudly.
    pub fn open(config: &ServerConfig) -> Result<Arc<Self>, ServerError> {
        let observer = ObserverHandle::from_sink(ObservabilityConfig::default(), NoopSink)
            .map_err(|error| ServerError::Configuration(error.to_string()))?;
        Self::open_with(config, observer, None)
    }

    /// Opens the canonical store named by `config` with an injected observer
    /// handle and clock.
    pub fn open_with(
        config: &ServerConfig,
        observer: ObserverHandle,
        clock: Option<Arc<dyn Clock>>,
    ) -> Result<Arc<Self>, ServerError> {
        let store = Arc::new(Store::open(&config.store_path, StoreConfig::default())?);
        let clock = clock
            .or_else(|| config.clock.clone())
            .unwrap_or_else(|| Arc::new(SystemClock));
        let mut settings = config.settings.clone().unwrap_or_default();
        if settings.local_store_path.is_none() {
            settings.local_store_path = Some(config.store_path.display().to_string());
        }
        let providers =
            crate::providers::compose_retrieval_providers(Arc::clone(&store), &settings);
        let backups_dir = config.resolved_backups_dir();
        let gaia = GaiaRuntime::compose(
            Arc::clone(&store),
            Arc::clone(&clock),
            &settings,
            &config.gaia,
            &config.store_path,
            &config.local_agent,
        )?;
        let usage_ledger = compose_usage_ledger(&config.usage_ledger, clock.as_ref())?;
        Ok(Self::compose_inner(
            AppParts {
                store,
                settings,
                clock,
                observer,
                providers,
                local_agent: config.local_agent.clone(),
                backups_dir,
            },
            Some(Arc::new(LocalHashSimilarity::new())),
            gaia,
            usage_ledger,
        ))
    }

    /// Composes the shared state over explicit parts with the deterministic
    /// default similarity port ([`LocalHashSimilarity`]).
    pub fn compose(parts: AppParts) -> Arc<Self> {
        Self::compose_with_similarity(parts, Some(Arc::new(LocalHashSimilarity::new())))
    }

    /// Composes the shared state over explicit parts and an injected semantic
    /// neighbourhood port. `None` is the documented keyword/degraded
    /// `find_related` path ([`RelatedDegradedReason::KeywordProvider`]).
    pub fn compose_with_similarity(
        parts: AppParts,
        similarity: Option<Arc<dyn SimilarityPort>>,
    ) -> Arc<Self> {
        Self::compose_inner(parts, similarity, None, None)
    }

    fn compose_inner(
        parts: AppParts,
        similarity: Option<Arc<dyn SimilarityPort>>,
        gaia_runtime: Option<GaiaRuntime>,
        usage_ledger: Option<Arc<UsageLedger>>,
    ) -> Arc<Self> {
        let engine = MemoryEngine::new(
            Arc::clone(&parts.store),
            Arc::clone(&parts.clock),
            parts.settings.clone(),
        );
        Arc::new(Self {
            store: parts.store,
            engine,
            settings: parts.settings,
            clock: parts.clock,
            observer: parts.observer,
            metrics: Arc::new(MetricsRegistry::default()),
            providers: parts.providers,
            selector: RulePlanSelector::new(),
            context: ContextAssembler::default(),
            similarity,
            local_agent: parts.local_agent,
            backups_dir: parts.backups_dir,
            gaia_runtime,
            usage_ledger,
        })
    }

    /// The canonical store.
    pub fn store(&self) -> &Arc<Store> {
        &self.store
    }

    /// The memory engine.
    pub fn engine(&self) -> &MemoryEngine {
        &self.engine
    }

    /// The multi-agent service over the canonical store and the injected
    /// clock (FASE 7 T3): every read, write, grant and transfer funnels through
    /// the storage query layer's own authorization.
    #[must_use]
    pub fn multi_agent(&self) -> MultiAgentService {
        MultiAgentService::new(Arc::clone(&self.store), Arc::clone(&self.clock))
    }

    /// The resolved settings snapshot.
    pub fn settings(&self) -> &RhizomaSettings {
        &self.settings
    }

    /// The injected clock.
    pub fn clock(&self) -> &Arc<dyn Clock> {
        &self.clock
    }

    /// The observability handle the surfaces record through.
    pub fn observer(&self) -> &ObserverHandle {
        &self.observer
    }

    /// The bounded local metrics registry: counts and digests only.
    pub fn metrics(&self) -> &Arc<MetricsRegistry> {
        &self.metrics
    }

    /// The local agent identity the loopback server acts as.
    pub fn local_agent(&self) -> &AgentId {
        &self.local_agent
    }

    /// The backups directory listed by the backups readout.
    pub fn backups_dir(&self) -> &PathBuf {
        &self.backups_dir
    }

    /// The context assembler of the composition root.
    pub fn context(&self) -> &ContextAssembler {
        &self.context
    }

    /// The host usage ledger of this session (usage-telemetry T3b), when the
    /// host configuration approved the opt-in with a path.
    pub fn usage_ledger(&self) -> Option<&Arc<UsageLedger>> {
        self.usage_ledger.as_ref()
    }

    /// One usage emission handle for this request (usage-telemetry T3b): the
    /// session ledger stamped with the injected clock's instant (the host
    /// boundary is the only place a clock is read; the library crates never
    /// are) and the local agent scope. `None` when the host configuration
    /// left the ledger off — the request paths then stay untouched.
    pub fn usage_emission(&self) -> Option<UsageEmission> {
        let ledger = self.usage_ledger.as_ref()?;
        let now_ms = self.clock.now().millis();
        Some(
            UsageEmission::new(Arc::clone(ledger), now_ms)
                .with_agent_scope(self.local_agent.as_str().to_string()),
        )
    }

    /// Builds the retrieval engine over the injected providers and clock.
    pub fn retriever(&self) -> Retriever<'_> {
        let records = self.providers.records.as_ref();
        self.retriever_with(records)
    }

    /// Builds the retrieval engine over an explicit record provider, keeping
    /// every other injected provider, capability and the clock of the
    /// composition root. Used by the service layer's caller-pool and
    /// scope-filtered search paths.
    pub fn retriever_with<'a>(&'a self, records: &'a dyn RecordProvider) -> Retriever<'a> {
        Retriever {
            selector: &self.selector,
            records,
            embedder: self.providers.embedder.as_deref(),
            reranker: self.providers.reranker.as_deref(),
            vectors: self.providers.vectors.as_deref(),
            graph: self.providers.graph.as_deref(),
            capabilities: self.providers.capabilities,
            clock: self.clock.as_ref(),
        }
    }

    /// The composed semantic neighbourhood port of `find_related`, when one is
    /// injected. `None` is the documented keyword/degraded path.
    pub fn similarity(&self) -> Option<&dyn SimilarityPort> {
        self.similarity.as_deref()
    }

    /// Whether a semantic provider is configured for retrieval.
    pub fn has_semantic_provider(&self) -> bool {
        self.providers.embedder.is_some() || self.providers.reranker.is_some()
    }

    /// Records one redacted event through the observer handle.
    pub fn observe(
        &self,
        level: Level,
        target: &str,
        message: &str,
        fields: BTreeMap<String, String>,
    ) {
        let timestamp_ms = u64::try_from(self.clock.now().millis()).unwrap_or(0);
        self.metrics.increment("observability_events_total", 1);
        self.metrics.record_digest("last_event_target", target);
        self.metrics.record_digest("last_event_message", message);
        let event = Event::new(level, target, message, fields, timestamp_ms);
        self.observer.record(&event);
    }

    /// The current instant from the injected clock.
    pub fn now(&self) -> Timestamp {
        self.clock.now()
    }
}

/// Deterministic display title of one record: the first non-empty line of its
/// content, trimmed and bounded to 120 characters.
///
/// The canonical Rust record carries no separate title field; this projection
/// is real data (never fabricated) and is used wherever the audited surfaces
/// expose a title.
pub fn display_title(content: &str) -> String {
    let first = content
        .lines()
        .map(str::trim)
        .find(|line| !line.is_empty())
        .unwrap_or("");
    first.chars().take(120).collect()
}

/// Latest product release plus source revision, shared by CLI, MCP and server.
pub const BUILD_ID: &str = env!("RHIZOMA_BUILD_ID");

/// The host usage ledger of one session (usage-telemetry T3b): the T1
/// [`UsageLedger`] over the approved opt-in, opened through the ledger API
/// (the file is created on the first write). Reuse only an epoch from this build.
/// A build change appends a new epoch stamped with the identity and start
/// instant. `None` keeps every emission path untouched: the ledger only
/// exists when the host configuration asks for it.
fn compose_usage_ledger(
    settings: &UsageLedgerSettings,
    clock: &dyn Clock,
) -> Result<Option<Arc<UsageLedger>>, ServerError> {
    let Some(config) = settings
        .ledger_config()
        .map_err(|error| ServerError::Configuration(format!("usage ledger: {error}")))?
    else {
        return Ok(None);
    };
    let ledger = UsageLedger::new(config)
        .map_err(|error| ServerError::Configuration(format!("usage ledger: {error}")))?;
    if ledger
        .epochs()
        .last()
        .is_none_or(|epoch| epoch.version() != BUILD_ID)
    {
        let started_at_ms = clock.now().millis();
        let version = BUILD_ID;
        let run_id = format!("{version}-{started_at_ms}");
        ledger
            .open_epoch(&run_id, version, started_at_ms)
            .map_err(|error| ServerError::Configuration(format!("usage ledger: {error}")))?;
    }
    Ok(Some(Arc::new(ledger)))
}
