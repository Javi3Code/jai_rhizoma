//! usage-telemetry F3 (spec S2): the search path must engage the configured
//! semantic provider instead of silently composing the keyword floor.
//!
//! The composition boundary is the only place providers are built, so these
//! tests pin three heads:
//!
//! * `compose_retrieval_providers` wires the embed/rerank providers and the
//!   read-path vector source when the resolved settings name an endpoint, and
//!   keeps the audited keyword floor when they do not;
//! * `AppState::open` (the CLI/server path) composes the semantic providers
//!   through the same boundary;
//! * the engine itself uses an injected semantic provider when one is reachable
//!   and degrades to the keyword floor with a closed reason when one is not —
//!   with deterministic stubs, never a socket.

use std::sync::Arc;

use rhizoma_domain::{
    AgentId, CapabilityState, Clock, DegradedReason, EpisodicBody, KindBody, MemoryId, MemoryKind,
    MemoryRecord, RhizomaSettings, Scope, SourceRef, Timestamp,
};
use rhizoma_observability::{InMemorySink, ObservabilityConfig, ObserverHandle};
use rhizoma_retrieval::{
    Capabilities, EmbedRole, Embedder, RetrievalError, RetrievalResult, RuleId, VectorSource,
};
use rhizoma_server::state::StoreRecordProvider;
use rhizoma_server::{
    AppParts, AppState, LiveEmbeddingSource, RetrievalProviders, ServerConfig,
    compose_retrieval_providers,
};
use rhizoma_storage::{Store, StoreConfig};
use rhizoma_vector::VectorEntry;
use tempfile::TempDir;

const AGENT: &str = "local";
const CREATED_MS: i64 = 1_600_000_000_000;
const LOOPBACK_EMBED: &str = "http://127.0.0.1:8082/v1";

fn agent(raw: &str) -> AgentId {
    AgentId::new(raw).expect("valid agent id")
}

fn mem_id(raw: &str) -> MemoryId {
    MemoryId::new(raw).expect("valid memory id")
}

struct FixedClock;

impl Clock for FixedClock {
    fn now(&self) -> Timestamp {
        Timestamp::from_millis(CREATED_MS).expect("valid timestamp")
    }
}

fn record(id: &str, content: &str) -> MemoryRecord {
    let owner_id = agent(AGENT);
    MemoryRecord::new(
        mem_id(id),
        content,
        MemoryKind::Episodic,
        KindBody::Episodic(
            EpisodicBody::new(
                "session-1",
                vec![owner_id.clone()],
                vec!["turn".to_string()],
                None,
            )
            .expect("valid episodic body"),
        ),
        Scope::Global,
        owner_id,
        SourceRef::new("test", None, None).expect("valid source"),
        Timestamp::from_millis(CREATED_MS).expect("valid timestamp"),
    )
    .expect("valid record")
}

/// A deterministic embedder stub: every text embeds to the same unit vector.
/// No model, no network: the seam the engine injects.
struct StubEmbedder;

impl Embedder for StubEmbedder {
    fn embed(&self, texts: &[String], _role: EmbedRole) -> RetrievalResult<Vec<Vec<f32>>> {
        Ok(texts.iter().map(|_| vec![1.0_f32, 0.0, 0.0]).collect())
    }

    fn name(&self) -> String {
        "stub-embedder".to_string()
    }
}

/// An unreachable provider stub: every embed call fails the way a refused
/// connection does, so the engine must degrade with its closed reason.
struct UnreachableEmbedder;

impl Embedder for UnreachableEmbedder {
    fn embed(&self, _texts: &[String], _role: EmbedRole) -> RetrievalResult<Vec<Vec<f32>>> {
        Err(RetrievalError::EmbedderFailed(
            "connection refused to the loopback embed endpoint".to_string(),
        ))
    }

    fn name(&self) -> String {
        "unreachable-embedder".to_string()
    }
}

/// A vector source stub standing for "the store holds vectors": one vector per
/// requested id that has a row here, absent otherwise.
struct TableVectors(Vec<(MemoryId, Vec<f32>)>);
impl VectorSource for TableVectors {
    fn vectors(&self, ids: &[MemoryId]) -> RetrievalResult<Vec<VectorEntry>> {
        let mut entries = Vec::new();
        for id in ids {
            if let Some((key, vector)) = self.0.iter().find(|(key, _)| key == id) {
                entries.push(VectorEntry::new(key.clone(), vector.clone()).expect("valid entry"));
            }
        }
        Ok(entries)
    }
}

/// An embedder stub that answers one vector short of the request: a short
/// provider response must refuse loudly, never silently drop the trailing
/// vectors (usage-telemetry F3 R2-002/R3-001).
struct ShortEmbedder;

impl Embedder for ShortEmbedder {
    fn embed(&self, texts: &[String], _role: EmbedRole) -> RetrievalResult<Vec<Vec<f32>>> {
        Ok(texts
            .iter()
            .skip(1)
            .map(|_| vec![1.0_f32, 0.0, 0.0])
            .collect())
    }

    fn name(&self) -> String {
        "short-embedder".to_string()
    }
}

/// An embedder stub that answers exactly one vector per requested text: the
/// aligned path of the read-path source.
struct MatchedEmbedder;

impl Embedder for MatchedEmbedder {
    fn embed(&self, texts: &[String], _role: EmbedRole) -> RetrievalResult<Vec<Vec<f32>>> {
        Ok(texts.iter().map(|_| vec![1.0_f32, 0.0, 0.0]).collect())
    }

    fn name(&self) -> String {
        "matched-embedder".to_string()
    }
}

fn semantic_capabilities() -> Capabilities {
    Capabilities {
        embedder: CapabilityState::Available,
        reranker: CapabilityState::Unavailable,
        graph: CapabilityState::Unavailable,
        vectors: CapabilityState::Available,
        temporal_fields: CapabilityState::Unavailable,
    }
}

/// A composed state over the seeded temp store with the given providers.
fn compose_with(dir: &TempDir, providers: RetrievalProviders) -> Arc<AppState> {
    let store = Arc::new(
        Store::open(dir.path().join("store.sqlite3"), StoreConfig::default()).expect("store opens"),
    );
    let observer = ObserverHandle::from_sink(ObservabilityConfig::default(), InMemorySink::new(16))
        .expect("valid observer config");
    AppState::compose(AppParts {
        store,
        settings: RhizomaSettings::default(),
        clock: Arc::new(FixedClock),
        observer,
        providers,
        local_agent: agent(AGENT),
        backups_dir: dir.path().join("backups"),
    })
}

fn keyword_providers(store: &Arc<Store>) -> RetrievalProviders {
    RetrievalProviders::keyword_only(Arc::clone(store))
}

fn seeded_store(dir: &TempDir) -> Arc<Store> {
    let store = Arc::new(
        Store::open(dir.path().join("store.sqlite3"), StoreConfig::default()).expect("store opens"),
    );
    let observer = ObserverHandle::from_sink(ObservabilityConfig::default(), InMemorySink::new(16))
        .expect("valid observer config");
    let state = AppState::compose(AppParts {
        store: Arc::clone(&store),
        settings: RhizomaSettings::default(),
        clock: Arc::new(FixedClock),
        observer,
        providers: keyword_providers(&store),
        local_agent: agent(AGENT),
        backups_dir: dir.path().join("backups"),
    });
    state
        .write_record(record("r1", "the cache server restarts after the upgrade"))
        .expect("seed write");
    state
        .write_record(record("r2", "graph database migration notes for the wiki"))
        .expect("seed write");
    store
}

fn open_state(dir: &TempDir, settings: RhizomaSettings) -> Arc<AppState> {
    let config = ServerConfig::new(dir.path().join("store.sqlite3")).with_settings(settings);
    AppState::open(&config).expect("state opens")
}

fn embed_settings(base_url: &str) -> RhizomaSettings {
    RhizomaSettings {
        embed_base_url: Some(base_url.to_string()),
        ..RhizomaSettings::default()
    }
}

// --- the composition boundary -------------------------------------------------

#[test]
fn composed_cache_waits_respect_the_provider_budget() {
    use std::{
        net::TcpListener,
        thread,
        time::{Duration, Instant},
    };
    let Ok(expected) = std::env::var("RHIZOMA_GATE_FIXTURE") else {
        for (timeout, expected) in [("1.2", "600ms"), ("6", "2s")] {
            let output = std::process::Command::new(std::env::current_exe().unwrap())
                .args([
                    "--exact",
                    "composed_cache_waits_respect_the_provider_budget",
                ])
                .env_clear()
                .env("RHIZOMA_GATE_FIXTURE", expected)
                .env("RHIZOMA_TIMEOUT", timeout)
                .output()
                .unwrap();
            let stdout = String::from_utf8_lossy(&output.stdout);
            assert!(
                output.status.success() && stdout.contains("1 passed"),
                "{stdout} {}",
                String::from_utf8_lossy(&output.stderr)
            );
        }
        return;
    };
    let dir = tempfile::tempdir().unwrap();
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    listener.set_nonblocking(true).unwrap();
    let settings = embed_settings(&format!("http://{}/v1", listener.local_addr().unwrap()));
    let providers = compose_retrieval_providers(seeded_store(&dir), &settings);
    let queries = providers.embedder.unwrap();
    let documents = providers.vectors.unwrap();
    let query = || queries.embed(&["cache".into()], EmbedRole::Query);
    let document = || documents.vectors(&[mem_id("r1")]);
    thread::scope(|scope| {
        let first = scope.spawn(query);
        let second = scope.spawn(document);
        let mut stalled = Vec::new();
        let start = Instant::now();
        while stalled.len() < 2 {
            match listener.accept() {
                Ok((socket, _)) => stalled.push(socket),
                Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                    thread::sleep(Duration::from_millis(5))
                }
                Err(e) => panic!("{e}"),
            }
            assert!(start.elapsed() < Duration::from_secs(3));
        }
        let waiting_query = scope.spawn(query);
        let waiting_doc = scope.spawn(document);
        let errors = [
            waiting_query.join().unwrap().unwrap_err(),
            waiting_doc.join().unwrap().unwrap_err(),
        ];
        drop(stalled);
        assert!(first.join().unwrap().is_err());
        assert!(second.join().unwrap().is_err());
        for error in errors {
            assert!(
                matches!(error, RetrievalError::EmbedderFailed(ref detail) if detail.contains("gate") && detail.contains(&format!("over {expected} by"))),
                "{error}"
            );
        }
    });
}

#[test]
fn the_configured_embed_endpoint_composes_the_semantic_providers() {
    let dir = tempfile::tempdir().expect("temp dir");
    let store = seeded_store(&dir);
    let providers =
        compose_retrieval_providers(Arc::clone(&store), &embed_settings(LOOPBACK_EMBED));
    assert!(
        providers.embedder.is_some(),
        "a configured embed endpoint must compose the embed provider"
    );
    assert!(
        providers.vectors.is_some(),
        "the semantic strategy needs a vector source; the read path supplies one"
    );
    assert!(
        providers.capabilities.embedded(),
        "the plan must see the semantic capability"
    );
    assert!(
        !providers.capabilities.reranker.is_available(),
        "an unconfigured rerank endpoint stays unavailable"
    );
}

#[test]
fn the_keyword_floor_survives_when_no_endpoint_is_configured() {
    let dir = tempfile::tempdir().expect("temp dir");
    let store = seeded_store(&dir);
    let providers = compose_retrieval_providers(Arc::clone(&store), &RhizomaSettings::default());
    assert!(
        providers.embedder.is_none(),
        "the audited default stays the keyword floor"
    );
    assert!(providers.vectors.is_none());
    assert_eq!(providers.capabilities, Capabilities::keyword_only());
}

#[test]
fn a_refused_provider_configuration_degrades_to_the_keyword_floor() {
    let dir = tempfile::tempdir().expect("temp dir");
    let store = seeded_store(&dir);
    // The local-only guard refuses a non-loopback endpoint at construction.
    let providers = compose_retrieval_providers(
        Arc::clone(&store),
        &embed_settings("https://api.nan.builders/v1"),
    );
    assert!(
        providers.embedder.is_none(),
        "a refused configuration never composes"
    );
    assert_eq!(providers.capabilities, Capabilities::keyword_only());
}

// --- the CLI/server open path --------------------------------------------------

#[test]
fn open_composes_the_semantic_providers_through_the_cli_path() {
    let dir = tempfile::tempdir().expect("temp dir");
    let state = open_state(&dir, embed_settings(LOOPBACK_EMBED));
    assert!(
        state.has_semantic_provider(),
        "the CLI search path must engage the configured provider (usage-telemetry F3)"
    );
}

#[test]
fn open_keeps_the_keyword_floor_by_default() {
    let dir = tempfile::tempdir().expect("temp dir");
    let state = open_state(&dir, RhizomaSettings::default());
    assert!(
        !state.has_semantic_provider(),
        "with no configured endpoint the audited keyword floor stays"
    );
}

// --- the engine behaviour through the service layer ----------------------------

#[test]
fn a_short_embedding_response_refuses_loudly_instead_of_dropping_vectors() {
    let dir = tempfile::tempdir().expect("temp dir");
    let store = seeded_store(&dir);
    let source = LiveEmbeddingSource::new(Arc::clone(&store), Arc::new(ShortEmbedder));
    let ids = [mem_id("r1"), mem_id("r2")];
    let error = source
        .vectors(&ids)
        .expect_err("a short response must refuse, never drop trailing vectors silently");
    match &error {
        RetrievalError::EmbedderFailed(message) => assert!(
            message.contains("cardinality"),
            "the refusal names the cardinality mismatch: {message}"
        ),
        other => panic!("the refusal is the typed embed failure, got {other}"),
    }
}

#[test]
fn the_read_path_source_embeds_one_vector_per_candidate_row() {
    let dir = tempfile::tempdir().expect("temp dir");
    let store = seeded_store(&dir);
    let source = LiveEmbeddingSource::new(Arc::clone(&store), Arc::new(MatchedEmbedder));
    let entries = source
        .vectors(&[mem_id("r1"), mem_id("r2")])
        .expect("the aligned path answers");
    assert_eq!(
        entries.len(),
        2,
        "one entry per candidate row with content, in request order"
    );
    let empty = source.vectors(&[]).expect("an empty request answers empty");
    assert!(empty.is_empty(), "no rows, no vectors, no embed call");
}

#[test]
fn the_semantic_provider_is_used_when_reachable_and_the_store_holds_vectors() {
    let dir = tempfile::tempdir().expect("temp dir");
    let store = seeded_store(&dir);
    let providers = RetrievalProviders {
        records: Arc::new(StoreRecordProvider::new(Arc::clone(&store))),
        embedder: Some(Arc::new(StubEmbedder)),
        reranker: None,
        vectors: Some(Arc::new(TableVectors(vec![(
            mem_id("r1"),
            vec![1.0, 0.0, 0.0],
        )]))),
        graph: None,
        capabilities: semantic_capabilities(),
    };
    let state = compose_with(&dir, providers);
    let result = state.search("cache server", 10).expect("search answers");
    assert_ne!(
        result.plan_trace.rule_id,
        RuleId::R0,
        "a reachable semantic provider must not prune the plan to the keyword floor"
    );
    assert!(
        !result
            .degraded_reasons
            .contains(&DegradedReason::NoSemanticProvider),
        "the degraded flag must not report a missing provider that was used"
    );
    let semantic_stage = result
        .plan_trace
        .stages
        .iter()
        .find(|stage| stage.stage == "semantic")
        .expect("the semantic stage is traced");
    assert!(
        semantic_stage.ran,
        "the semantic stage must actually run when a provider is reachable"
    );
    assert!(!result.results.is_empty(), "the store rows still answer");
    assert!(
        result.results.iter().any(|hit| hit.semantic_score > 0.0),
        "a hit carries the semantic signal the provider produced"
    );
}

#[test]
fn the_search_degrades_to_the_keyword_floor_when_the_provider_is_unreachable() {
    let dir = tempfile::tempdir().expect("temp dir");
    let store = seeded_store(&dir);
    let providers = RetrievalProviders {
        records: Arc::new(StoreRecordProvider::new(Arc::clone(&store))),
        embedder: Some(Arc::new(UnreachableEmbedder)),
        reranker: None,
        vectors: Some(Arc::new(TableVectors(vec![]))),
        graph: None,
        capabilities: semantic_capabilities(),
    };
    let state = compose_with(&dir, providers);
    let result = state.search("cache server", 10).expect("search answers");
    assert!(
        result
            .degraded_reasons
            .contains(&DegradedReason::ProviderError),
        "the unreachable provider degrades with its closed reason"
    );
    let semantic_stage = result
        .plan_trace
        .stages
        .iter()
        .find(|stage| stage.stage == "semantic")
        .expect("the semantic stage is traced");
    assert!(
        !semantic_stage.ran,
        "the semantic stage never pretends to have run"
    );
    assert!(
        !result.results.is_empty(),
        "the keyword floor still answers the query"
    );
    for hit in &result.results {
        assert_eq!(hit.semantic_score, 0.0, "no invented semantic signal");
    }
}

#[test]
fn the_unconfigured_search_still_reports_no_semantic_provider() {
    let dir = tempfile::tempdir().expect("temp dir");
    let store = seeded_store(&dir);
    let state = compose_with(&dir, keyword_providers(&store));
    let result = state.search("cache server", 10).expect("search answers");
    assert_eq!(result.plan_trace.rule_id, RuleId::R0);
    assert!(
        result
            .degraded_reasons
            .contains(&DegradedReason::NoSemanticProvider)
    );
}
