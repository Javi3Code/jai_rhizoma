//! T1 (spec S1): the persistent embedding sidecar (ADR-007 derived/disposable
//! RZCS snapshot + RZJC journal) wired into the live search path.
//!
//! These tests pin the four behaviours the sidecar must have:
//!
//! * a repeated identical pool request performs zero embedding computations
//!   (observable through a counting fake provider);
//! * the sidecar round-trips across a store reopen (persistence, not just an
//!   in-memory cache);
//! * a corrupt or missing sidecar degrades to a recompute and never surfaces
//!   an error to the caller (derived and disposable);
//! * an edited record is never served a stale embedding (invalidation by
//!   content fingerprint);
//! * end to end, a repeated identical semantic search performs zero embedding
//!   computations through the composed providers.
//!
//! The two `#[ignore]` measurement harnesses print own-scenario before/after
//! latency numbers; they are run explicitly with `--ignored --nocapture`.

use std::net::{TcpStream, ToSocketAddrs};
use std::sync::Arc;
use std::sync::atomic::{AtomicI64, AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use rhizoma_domain::{
    AgentId, CapabilityState, Clock, EpisodicBody, KindBody, MemoryId, MemoryKind, MemoryRecord,
    RhizomaSettings, Scope, SourceRef, Timestamp,
};
use rhizoma_observability::{InMemorySink, ObservabilityConfig, ObserverHandle};
use rhizoma_retrieval::{Capabilities, EmbedRole, Embedder, RetrievalResult, RuleId, VectorSource};
use rhizoma_server::providers::{CachedQueryEmbedder, PersistentEmbeddingSource};
use rhizoma_server::state::StoreRecordProvider;
use rhizoma_server::{AppParts, AppState, RetrievalProviders, ServerConfig};
use rhizoma_storage::{Store, StoreConfig};
use tempfile::TempDir;

const AGENT: &str = "local";
const CREATED_MS: i64 = 1_600_000_000_000;
const LOOPBACK_EMBED: &str = "http://127.0.0.1:8082/v1";
const LOOPBACK_EMBED_MODEL: &str = "Qwen3-Embedding-0.6B-4bit-DWQ";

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

/// A clock the test steps forward: a version append lands at a later record
/// time than the version it supersedes.
struct ManualClock(AtomicI64);

impl ManualClock {
    fn new() -> Self {
        Self(AtomicI64::new(CREATED_MS))
    }

    fn advance_to(&self, millis: i64) {
        self.0.store(millis, Ordering::SeqCst);
    }
}

impl Clock for ManualClock {
    fn now(&self) -> Timestamp {
        Timestamp::from_millis(self.0.load(Ordering::SeqCst)).expect("valid timestamp")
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

/// A deterministic counting embedder: every text embeds to a 4-component
/// vector derived from its first bytes, and every call is counted. No model,
/// no network: the observable seam for "zero embedding computations".
#[derive(Default)]
struct CountingEmbedder {
    calls: AtomicUsize,
    embedded_texts: AtomicUsize,
}

impl CountingEmbedder {
    fn calls(&self) -> usize {
        self.calls.load(Ordering::SeqCst)
    }

    fn embedded_texts(&self) -> usize {
        self.embedded_texts.load(Ordering::SeqCst)
    }
}

fn vector_for(text: &str) -> Vec<f32> {
    let mut vector = Vec::with_capacity(4);
    for index in 0..4 {
        let byte = text.as_bytes().get(index).copied().unwrap_or(7);
        vector.push(f32::from(byte) / 255.0 + 0.1);
    }
    vector
}

impl Embedder for CountingEmbedder {
    fn embed(&self, texts: &[String], _role: EmbedRole) -> RetrievalResult<Vec<Vec<f32>>> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        self.embedded_texts.fetch_add(texts.len(), Ordering::SeqCst);
        Ok(texts.iter().map(|text| vector_for(text)).collect())
    }

    fn name(&self) -> String {
        "counting-embedder".to_string()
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

/// The seeded two-record store plus the composed state that can edit records
/// and the steppable clock the edits land on.
fn seeded(dir: &TempDir) -> (Arc<AppState>, Arc<Store>, Arc<ManualClock>) {
    let store = Arc::new(
        Store::open(dir.path().join("store.sqlite3"), StoreConfig::default()).expect("store opens"),
    );
    let observer = ObserverHandle::from_sink(ObservabilityConfig::default(), InMemorySink::new(16))
        .expect("valid observer config");
    let clock = Arc::new(ManualClock::new());
    let clock_dyn: Arc<dyn Clock> = clock.clone();
    let state = AppState::compose(AppParts {
        store: Arc::clone(&store),
        settings: RhizomaSettings::default(),
        clock: clock_dyn,
        observer,
        providers: RetrievalProviders::keyword_only(Arc::clone(&store)),
        local_agent: agent(AGENT),
        backups_dir: dir.path().join("backups"),
    });
    state
        .write_record(record("r1", "the cache server restarts after the upgrade"))
        .expect("seed write");
    state
        .write_record(record("r2", "graph database migration notes for the wiki"))
        .expect("seed write");
    (state, store, clock)
}

/// A store seeded with `count` bulk records (`b000`..`bNNN`) for the
/// measurement harnesses and the compaction round-trip.
fn seeded_bulk(dir: &TempDir, count: usize) -> Arc<Store> {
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
        providers: RetrievalProviders::keyword_only(Arc::clone(&store)),
        local_agent: agent(AGENT),
        backups_dir: dir.path().join("backups"),
    });
    for index in 0..count {
        state
            .write_record(record(
                &format!("b{index:03}"),
                &format!(
                    "bulk record {index} about topic {index} with varied words for the corpus"
                ),
            ))
            .expect("bulk write");
    }
    store
}

fn bulk_ids(count: usize) -> Vec<MemoryId> {
    (0..count)
        .map(|index| mem_id(&format!("b{index:03}")))
        .collect()
}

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

fn snapshot_path(dir: &TempDir) -> std::path::PathBuf {
    dir.path().join("store.sqlite3.embeddings.rzcs")
}

fn journal_path(dir: &TempDir) -> std::path::PathBuf {
    dir.path().join("store.sqlite3.embeddings.rzjc")
}

// --- the cache behaviour -------------------------------------------------------

#[test]
fn a_repeated_identical_pool_request_performs_zero_embed_computations_on_the_second_call() {
    let dir = tempfile::tempdir().expect("temp dir");
    let (_state, store, _clock) = seeded(&dir);
    let counting = Arc::new(CountingEmbedder::default());
    let counting_dyn: Arc<dyn Embedder> = counting.clone();
    let source = PersistentEmbeddingSource::open(Arc::clone(&store), Arc::clone(&counting_dyn));
    let ids = [mem_id("r1"), mem_id("r2")];
    let first = source.vectors(&ids).expect("the cold path answers");
    assert_eq!(first.len(), 2, "one vector per candidate row with content");
    assert_eq!(
        counting.calls(),
        1,
        "the cold path embeds the pool in one batch"
    );
    assert_eq!(counting.embedded_texts(), 2);
    let second = source.vectors(&ids).expect("the warm path answers");
    assert_eq!(second, first, "the warm path serves the cached vectors");
    assert_eq!(
        counting.calls(),
        1,
        "a repeated identical request performs zero embedding computations"
    );
    assert_eq!(counting.embedded_texts(), 2);
}

#[test]
fn the_sidecar_round_trips_across_a_store_reopen() {
    let dir = tempfile::tempdir().expect("temp dir");
    let store = seeded_bulk(&dir, 70);
    let counting = Arc::new(CountingEmbedder::default());
    let counting_dyn: Arc<dyn Embedder> = counting.clone();
    let ids = bulk_ids(70);
    {
        let source = PersistentEmbeddingSource::open(Arc::clone(&store), Arc::clone(&counting_dyn));
        let entries = source.vectors(&ids).expect("the cold path answers");
        assert_eq!(entries.len(), 70);
        assert_eq!(counting.calls(), 1);
    }
    assert!(
        snapshot_path(&dir).exists(),
        "the compacted snapshot sidecar exists next to the store"
    );
    assert!(
        journal_path(&dir).exists(),
        "the journal sidecar exists next to the store"
    );
    let counting_reopened = Arc::new(CountingEmbedder::default());
    let counting_reopened_dyn: Arc<dyn Embedder> = counting_reopened.clone();
    let source =
        PersistentEmbeddingSource::open(Arc::clone(&store), Arc::clone(&counting_reopened_dyn));
    let entries = source.vectors(&ids).expect("the warm path answers");
    assert_eq!(entries.len(), 70);
    assert_eq!(
        counting_reopened.calls(),
        0,
        "the reopened source serves the persisted vectors with zero embed calls"
    );
    assert_eq!(counting_reopened.embedded_texts(), 0);
}

#[test]
fn a_corrupt_sidecar_degrades_to_recompute_without_surfacing_an_error() {
    let dir = tempfile::tempdir().expect("temp dir");
    let (_state, store, _clock) = seeded(&dir);
    let counting = Arc::new(CountingEmbedder::default());
    let counting_dyn: Arc<dyn Embedder> = counting.clone();
    let first = {
        let source = PersistentEmbeddingSource::open(Arc::clone(&store), Arc::clone(&counting_dyn));
        source
            .vectors(&[mem_id("r1"), mem_id("r2")])
            .expect("the cold path answers")
    };
    std::fs::write(snapshot_path(&dir), b"not-a-snapshot").expect("overwrite snapshot");
    std::fs::write(journal_path(&dir), b"not-a-journal").expect("overwrite journal");
    let counting_reopened = Arc::new(CountingEmbedder::default());
    let counting_reopened_dyn: Arc<dyn Embedder> = counting_reopened.clone();
    let source =
        PersistentEmbeddingSource::open(Arc::clone(&store), Arc::clone(&counting_reopened_dyn));
    let second = source
        .vectors(&[mem_id("r1"), mem_id("r2")])
        .expect("a corrupt sidecar never surfaces an error to the caller");
    assert_eq!(second, first, "the recompute reproduces the same vectors");
    assert_eq!(
        counting_reopened.calls(),
        1,
        "the corrupt sidecar degrades to a recompute"
    );
}

#[test]
fn a_corrupt_snapshot_still_replays_a_valid_journal() {
    let dir = tempfile::tempdir().expect("temp dir");
    let (_state, store, _clock) = seeded(&dir);
    let counting = Arc::new(CountingEmbedder::default());
    let counting_dyn: Arc<dyn Embedder> = counting.clone();
    {
        let source = PersistentEmbeddingSource::open(Arc::clone(&store), Arc::clone(&counting_dyn));
        source
            .vectors(&[mem_id("r1"), mem_id("r2")])
            .expect("the cold path answers");
    }
    // Two entries stay below the compaction threshold: the journal carries the
    // only persisted state. Corrupting the snapshot must not lose it.
    std::fs::write(snapshot_path(&dir), b"not-a-snapshot").expect("overwrite snapshot");
    let counting_reopened = Arc::new(CountingEmbedder::default());
    let counting_reopened_dyn: Arc<dyn Embedder> = counting_reopened.clone();
    let source =
        PersistentEmbeddingSource::open(Arc::clone(&store), Arc::clone(&counting_reopened_dyn));
    let entries = source
        .vectors(&[mem_id("r1"), mem_id("r2")])
        .expect("the journal replay answers");
    assert_eq!(
        counting_reopened.calls(),
        0,
        "the valid journal replays over the corrupt snapshot with zero embed calls"
    );
    assert_eq!(entries.len(), 2);
}

#[test]
fn an_edited_record_is_never_served_a_stale_embedding() {
    let dir = tempfile::tempdir().expect("temp dir");
    let (state, store, clock) = seeded(&dir);
    let counting = Arc::new(CountingEmbedder::default());
    let counting_dyn: Arc<dyn Embedder> = counting.clone();
    let source = PersistentEmbeddingSource::open(Arc::clone(&store), Arc::clone(&counting_dyn));
    let ids = [mem_id("r1"), mem_id("r2")];
    let first = source.vectors(&ids).expect("the cold path answers");
    assert_eq!(counting.calls(), 1);
    clock.advance_to(CREATED_MS + 5_000);
    state
        .write_record(record(
            "r1",
            "entirely different content about compilers and parsers",
        ))
        .expect("edit write");
    let second = source.vectors(&ids).expect("the after-edit path answers");
    assert_eq!(
        counting.calls(),
        2,
        "the edited record is re-embedded, the untouched one stays cached"
    );
    assert_eq!(
        counting.embedded_texts(),
        3,
        "only the edited record is re-embedded"
    );
    assert_ne!(
        second[0].vector, first[0].vector,
        "the stale embedding is not served after the edit"
    );
    assert_eq!(
        second[1].vector, first[1].vector,
        "the untouched record keeps its vector"
    );
    let third = source.vectors(&ids).expect("the warm path answers");
    assert_eq!(
        counting.calls(),
        2,
        "the new vector is cached after the re-embed"
    );
    assert_eq!(third[0].vector, second[0].vector);
}

// --- the composed search path ---------------------------------------------------

#[test]
fn the_query_cache_answers_a_repeated_query_without_re_embedding() {
    let counting = Arc::new(CountingEmbedder::default());
    let counting_dyn: Arc<dyn Embedder> = counting.clone();
    let cached = CachedQueryEmbedder::new(Arc::clone(&counting_dyn));
    let first = cached
        .embed(&["hello world".to_string()], EmbedRole::Query)
        .expect("the query answers");
    let second = cached
        .embed(&["hello world".to_string()], EmbedRole::Query)
        .expect("the repeated query answers");
    assert_eq!(first, second);
    assert_eq!(
        counting.calls(),
        1,
        "the repeated query is served from the cache"
    );
    let document = cached
        .embed(&["hello world".to_string()], EmbedRole::Document)
        .expect("the document answers");
    assert_eq!(
        counting.calls(),
        2,
        "the document role passes through uncached"
    );
    assert_eq!(document, first);
}

#[test]
fn a_repeated_identical_search_performs_zero_embed_computations_on_the_second_search() {
    let dir = tempfile::tempdir().expect("temp dir");
    let (_state, store, _clock) = seeded(&dir);
    let counting = Arc::new(CountingEmbedder::default());
    let counting_dyn: Arc<dyn Embedder> = counting.clone();
    let embedder: Arc<dyn Embedder> = Arc::new(CachedQueryEmbedder::new(Arc::clone(&counting_dyn)));
    let providers = RetrievalProviders {
        records: Arc::new(StoreRecordProvider::new(Arc::clone(&store))),
        embedder: Some(embedder),
        reranker: None,
        vectors: Some(Arc::new(PersistentEmbeddingSource::open(
            Arc::clone(&store),
            Arc::clone(&counting_dyn),
        ))),
        graph: None,
        capabilities: semantic_capabilities(),
    };
    let state = compose_with(&dir, providers);
    let first = state
        .search("cache server", 10)
        .expect("the first search answers");
    let calls_after_first = counting.calls();
    assert!(
        calls_after_first >= 2,
        "the first search embeds the query and the candidate pool ({calls_after_first} calls)"
    );
    let semantic_stage = first
        .plan_trace
        .stages
        .iter()
        .find(|stage| stage.stage == "semantic")
        .expect("the semantic stage is traced");
    assert!(
        semantic_stage.ran,
        "the semantic stage runs on the first search"
    );
    let second = state
        .search("cache server", 10)
        .expect("the second search answers");
    assert_eq!(
        counting.calls(),
        calls_after_first,
        "the repeated identical search performs zero embedding computations"
    );
    assert!(!first.results.is_empty(), "the first search answers");
    assert!(!second.results.is_empty(), "the second search answers");
    assert!(
        second.results.iter().any(|hit| hit.semantic_score > 0.0),
        "the second search still carries the semantic signal"
    );
    assert_ne!(
        second.plan_trace.rule_id,
        RuleId::R0,
        "the repeated search stays on the semantic plan"
    );
}

// --- the measurement harnesses (own-scenario numbers, run explicitly) ------------

#[test]
#[ignore = "measurement harness: run with --ignored --nocapture; prints fake-provider own-scenario latency numbers"]
fn measure_repeated_search_latency_fake_provider() {
    let dir = tempfile::tempdir().expect("temp dir");
    let store = seeded_bulk(&dir, 200);
    let counting = Arc::new(CountingEmbedder::default());
    let counting_dyn: Arc<dyn Embedder> = counting.clone();
    let embedder: Arc<dyn Embedder> = Arc::new(CachedQueryEmbedder::new(Arc::clone(&counting_dyn)));
    let providers = RetrievalProviders {
        records: Arc::new(StoreRecordProvider::new(Arc::clone(&store))),
        embedder: Some(embedder),
        reranker: None,
        vectors: Some(Arc::new(PersistentEmbeddingSource::open(
            Arc::clone(&store),
            Arc::clone(&counting_dyn),
        ))),
        graph: None,
        capabilities: semantic_capabilities(),
    };
    let state = compose_with(&dir, providers);
    let query = "bulk record 042 about topic 42 with varied words";
    let cold_start = Instant::now();
    let cold = state.search(query, 10).expect("the cold search answers");
    let cold_ms = cold_start.elapsed().as_secs_f64() * 1000.0;
    let calls_after_cold = counting.calls();
    let mut warm_ms = [0.0f64; 5];
    for sample in &mut warm_ms {
        let start = Instant::now();
        let warm = state.search(query, 10).expect("the warm search answers");
        *sample = start.elapsed().as_secs_f64() * 1000.0;
        assert!(!warm.results.is_empty());
    }
    let calls_after_warm = counting.calls();
    let warm_avg = warm_ms.iter().sum::<f64>() / warm_ms.len() as f64;
    println!(
        "fake-provider measurement (own scenario, 200 records, deterministic fake embedder): \
         cold={cold_ms:.3}ms warm_min={:.3}ms warm_avg={warm_avg:.3}ms \
         embed_calls_cold={calls_after_cold} embed_calls_after_warm={calls_after_warm}",
        warm_ms.iter().copied().fold(f64::INFINITY, f64::min),
    );
    assert!(!cold.results.is_empty());
    assert_eq!(
        calls_after_cold, calls_after_warm,
        "the warm searches perform zero embedding computations"
    );
}

/// Whether the loopback embed endpoint accepts a TCP connection: the harness
/// skips with a clear message instead of measuring (or silently degrading to
/// keyword-floor numbers) when the local inference server is not running
/// (R3-loopback-harness-needs-server).
fn loopback_embed_reachable() -> bool {
    let authority = LOOPBACK_EMBED
        .trim_start_matches("http://")
        .trim_end_matches("/v1");
    let Ok(addrs) = authority.to_socket_addrs() else {
        return false;
    };
    addrs
        .into_iter()
        .any(|addr| TcpStream::connect_timeout(&addr, Duration::from_secs(2)).is_ok())
}

#[test]
#[ignore = "measurement harness: run with --ignored --nocapture against the local loopback inference server (127.0.0.1:8082)"]
fn measure_repeated_search_latency_loopback() {
    if !loopback_embed_reachable() {
        println!(
            "SKIP: the loopback measurement harness needs the local inference server at \
             {LOOPBACK_EMBED}; it is not reachable, so no loopback numbers are measured. \
             Start the server (or use the fake-provider harness) and re-run with \
             --ignored --nocapture."
        );
        return;
    }
    let dir = tempfile::tempdir().expect("temp dir");
    // The records persist to the store file; `AppState::open` reopens it.
    seeded_bulk(&dir, 120);
    let settings = RhizomaSettings {
        embed_base_url: Some(LOOPBACK_EMBED.to_string()),
        embed_model: Some(LOOPBACK_EMBED_MODEL.to_string()),
        ..RhizomaSettings::default()
    };
    let config = ServerConfig::new(dir.path().join("store.sqlite3")).with_settings(settings);
    let state = AppState::open(&config).expect("the state opens");
    assert!(
        state.has_semantic_provider(),
        "the loopback endpoint composes the semantic providers"
    );
    let query = "bulk record 042 about topic 42 with varied words";
    let cold_start = Instant::now();
    let cold = state.search(query, 10).expect("the cold search answers");
    let cold_ms = cold_start.elapsed().as_secs_f64() * 1000.0;
    let cold_semantic = cold
        .plan_trace
        .stages
        .iter()
        .find(|stage| stage.stage == "semantic")
        .is_some_and(|stage| stage.ran);
    let mut warm_ms = [0.0f64; 5];
    for sample in &mut warm_ms {
        let start = Instant::now();
        let warm = state.search(query, 10).expect("the warm search answers");
        *sample = start.elapsed().as_secs_f64() * 1000.0;
        assert!(!warm.results.is_empty());
    }
    let warm_avg = warm_ms.iter().sum::<f64>() / warm_ms.len() as f64;
    println!(
        "loopback measurement (own scenario, 120 records, {LOOPBACK_EMBED_MODEL} at {LOOPBACK_EMBED}): \
         cold={cold_ms:.3}ms warm_min={:.3}ms warm_avg={warm_avg:.3}ms cold_semantic_ran={cold_semantic}",
        warm_ms.iter().copied().fold(f64::INFINITY, f64::min),
    );
    assert!(!cold.results.is_empty());
}
