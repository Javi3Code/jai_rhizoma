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
use std::sync::atomic::{AtomicI64, AtomicUsize, Ordering};
use std::sync::mpsc;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use rhizoma_domain::{
    AgentId, CapabilityState, Clock, EpisodicBody, KindBody, MemoryId, MemoryKind, MemoryRecord,
    RhizomaSettings, Scope, SourceRef, Timestamp,
};
use rhizoma_observability::{InMemorySink, ObservabilityConfig, ObserverHandle};
use rhizoma_retrieval::{
    Capabilities, EmbedRole, Embedder, RetrievalError, RetrievalResult, RuleId, VectorSource,
};
use rhizoma_server::providers::{CachedQueryEmbedder, PersistentEmbeddingSource};
use rhizoma_server::state::StoreRecordProvider;
use rhizoma_server::{AppParts, AppState, RetrievalProviders, ServerConfig};
use rhizoma_storage::{Store, StoreConfig};
use tempfile::TempDir;

const AGENT: &str = "local";
const CREATED_MS: i64 = 1_600_000_000_000;
const LOOPBACK_EMBED: &str = "http://127.0.0.1:8082/v1";
/// The cache identity every test embedder in this file reports. The doubles
/// below stand in for ONE logical embedding function, and
/// `PersistentEmbeddingSource::open` keys the sidecar identity on
/// `embedder.name()` — a shared name keeps the identity stable across the
/// warm/active sources so entries are never pruned as foreign before the
/// durability check runs.
const EMBEDDER_IDENTITY: &str = "counting-embedder";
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

/// A store seeded with the given `(id, content)` records plus the composed
/// state and the steppable clock (the [`seeded`] shape with explicit rows).
fn seeded_records(
    dir: &TempDir,
    records: &[(&str, &str)],
) -> (Arc<AppState>, Arc<Store>, Arc<ManualClock>) {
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
    for (id, content) in records {
        state.write_record(record(id, content)).expect("seed write");
    }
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

fn expanded_state(
    dir: &TempDir,
    store: &Arc<Store>,
    model: &Arc<CountingEmbedder>,
) -> Arc<AppState> {
    compose_with(
        dir,
        RetrievalProviders {
            records: Arc::new(StoreRecordProvider::new(Arc::clone(store))),
            embedder: Some(model.clone()),
            vectors: Some(Arc::new(PersistentEmbeddingSource::open(
                Arc::clone(store),
                model.clone(),
            ))),
            reranker: None,
            graph: None,
            capabilities: semantic_capabilities(),
        },
    )
}

#[test]
fn expanded_keyword_scope_precedes_top_k_without_a_model() {
    let dir = tempfile::tempdir().unwrap();
    let (state, _, _) = seeded_records(&dir, &[("z", "cache server notes")]);
    let mut other = record("a", "cache server");
    other.scope = Scope::Private(agent(AGENT));
    state.write_record(other).unwrap();
    let result = state
        .search_expanded("cache server", 1, Some(&Scope::Global))
        .unwrap();
    assert_eq!(result.results.len(), 1);
    assert_eq!(result.results[0].id, mem_id("z"));
    assert_eq!(result.explanations[0].id, "z");
    assert_eq!(
        state.search("cache server", 1).unwrap().results[0].id,
        mem_id("a")
    );
}

#[test]
fn expanded_search_never_embeds_or_returns_quarantine() {
    let dir = tempfile::tempdir().unwrap();
    let (plain, store, _) = seeded_records(&dir, &[("visible", "cache server notes")]);
    let mut hidden = record("hidden", "cache server");
    hidden.status = rhizoma_domain::MemoryStatus::Quarantined;
    plain.write_record(hidden).unwrap();
    let model = Arc::new(CountingEmbedder::default());
    let state = expanded_state(&dir, &store, &model);
    let result = state.search_expanded("cache server", 10, None).unwrap();
    assert_eq!(model.embedded_texts(), 2, "query and one visible record");
    for answer in [
        result,
        plain.search_expanded("cache server", 10, None).unwrap(),
        state.search("cache server", 10).unwrap(),
    ] {
        assert_eq!(answer.results.len(), 1);
        assert_eq!(answer.results[0].id, mem_id("visible"));
        assert_eq!(answer.explanations.len(), 1);
        assert_eq!(answer.explanations[0].id, "visible");
    }
}

#[test]
fn expanded_overflow_keeps_the_best_late_match_and_never_calls_the_model() {
    for (count, bytes) in [(256, 1), (1, 512 * 1024)] {
        let dir = tempfile::tempdir().unwrap();
        let store = seeded_bulk(&dir, count - 1);
        let model = Arc::new(CountingEmbedder::default());
        let state = expanded_state(&dir, &store, &model);
        state.write_record(record("m", &"x".repeat(bytes))).unwrap();
        state.write_record(record("z", "cache server")).unwrap();
        let result = state.search_expanded("cache server", 1, None).unwrap();
        assert_eq!(model.calls(), 0);
        assert_eq!(
            result.degraded_reason,
            Some(rhizoma_domain::DegradedReason::LlmBudgetExhausted)
        );
        assert_eq!(result.results.len(), 1);
        assert_eq!(result.results[0].id, mem_id("z"));
        assert_eq!(result.explanations[0].id, "z");
    }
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

/// Keep the grep-stable marker distinct from diagnostic events on stderr.
/// A TCP connection alone does not establish that the semantic stage ran.
const LOOPBACK_HARNESS_MARKER: &str = "RZ_LOOPBACK_HARNESS";

/// Time the cold search (index 0) and five warm searches. Never include a
/// lexical fallback in the sample or read the clock around diagnostic I/O.
fn loopback_samples(
    mut search: impl FnMut(usize) -> rhizoma_retrieval::SearchResult,
    mut emit: impl FnMut(String),
) -> Option<[f64; 6]> {
    let mut samples = [0.0; 6];
    for (i, sample) in samples.iter_mut().enumerate() {
        emit(format!("RZ_SAMPLE start index={i}"));
        let start = Instant::now();
        let answer = search(i);
        let elapsed = start.elapsed();
        let ran = answer
            .plan_trace
            .stages
            .iter()
            .any(|stage| stage.stage == "semantic" && stage.ran);
        let status = if ran { "complete" } else { "skipped" };
        emit(format!(
            "RZ_SAMPLE {status} index={i} elapsed_us={}",
            elapsed.as_micros()
        ));
        assert!(!answer.results.is_empty(), "empty result for sample {i}");
        if !ran {
            return None;
        }
        *sample = elapsed.as_secs_f64() * 1000.0;
    }
    Some(samples)
}

fn loopback_harness_marker(measured: bool) -> String {
    format!(
        "{LOOPBACK_HARNESS_MARKER}: {}",
        if measured { "MEASURED" } else { "SKIP" }
    )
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
        println!("{}", loopback_harness_marker(false));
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
    let Some(samples) = loopback_samples(
        |_| {
            state
                .search(query, 10)
                .expect("the loopback search answers")
        },
        |event| eprintln!("{event}"),
    ) else {
        println!("SKIP: semantic stage unavailable; no loopback latency reported.");
        println!("{}", loopback_harness_marker(false));
        return;
    };
    let cold_ms = samples[0];
    let warm_ms = &samples[1..];
    let warm_avg = warm_ms.iter().sum::<f64>() / warm_ms.len() as f64;
    println!(
        "loopback measurement (own scenario, 120 records, {LOOPBACK_EMBED_MODEL} at {LOOPBACK_EMBED}): \
         cold={cold_ms:.3}ms warm_min={:.3}ms warm_avg={warm_avg:.3}ms cold_semantic_ran=true",
        warm_ms.iter().copied().fold(f64::INFINITY, f64::min),
    );
    println!("{}", loopback_harness_marker(true));
}

// --- F4: the sidecar health counters are observable through the public
// --- status surface (the AppState read view), not only through the source
// --- handle the composition owns.

#[test]
fn sidecar_stats_are_observable_through_the_status_surface() {
    let dir = tempfile::tempdir().expect("temp dir");
    let (_state, store, _clock) = seeded(&dir);
    let counting = Arc::new(CountingEmbedder::default());
    let counting_dyn: Arc<dyn Embedder> = counting.clone();
    let source = Arc::new(PersistentEmbeddingSource::open(
        Arc::clone(&store),
        Arc::clone(&counting_dyn),
    ));
    let embedder: Arc<dyn Embedder> = Arc::new(CachedQueryEmbedder::new(Arc::clone(&counting_dyn)));
    let state = compose_with(
        &dir,
        RetrievalProviders {
            records: Arc::new(StoreRecordProvider::new(Arc::clone(&store))),
            embedder: Some(embedder),
            reranker: None,
            vectors: Some(Arc::clone(&source) as Arc<dyn VectorSource>),
            graph: None,
            capabilities: semantic_capabilities(),
        },
    );
    // No search yet: the sidecar is composed but idle.
    let idle = state.sidecar_stats();
    assert_eq!(
        idle["available"], true,
        "the composed sidecar is observable: {idle}"
    );
    assert_eq!(idle["hits"], 0);
    assert_eq!(idle["misses"], 0);
    assert_eq!(idle["persistence_failures"], 0);

    // Drive the sidecar directly for deterministic counts: one cold batch
    // (both seeded rows miss and embed) and one warm batch (both rows are
    // served from the sidecar). The composed search path is pinned by the
    // zero-recompute test above; this test pins that the counters the sidecar
    // accumulates are readable through the public status surface.
    let ids = [mem_id("r1"), mem_id("r2")];
    source.vectors(&ids).expect("the cold path answers");
    source.vectors(&ids).expect("the warm path answers");

    let report = state.sidecar_stats();
    assert_eq!(
        report["hits"], 2,
        "the warm batch served both rows: {report}"
    );
    assert_eq!(
        report["misses"], 2,
        "the cold batch missed both rows: {report}"
    );
    assert_eq!(
        report["persistence_failures"], 0,
        "a healthy sidecar reports no persistence failures: {report}"
    );
    // The counters agree with the source handle the composition owns.
    let direct = source.stats();
    assert_eq!(report["hits"], direct.hits);
    assert_eq!(report["misses"], direct.misses);
    assert_eq!(report["persistence_failures"], direct.persistence_failures);
}

#[test]
fn the_status_surface_reports_honest_unavailability_without_a_sidecar() {
    let dir = tempfile::tempdir().expect("temp dir");
    let (state, _store, _clock) = seeded(&dir);
    let report = state.sidecar_stats();
    assert_eq!(
        report["available"], false,
        "the keyword floor has no sidecar to report: {report}"
    );
    assert!(
        report["reason"]
            .as_str()
            .is_some_and(|reason| !reason.is_empty()),
        "the unavailability names its reason: {report}"
    );
}

// --- F5: the single-flight gate has a bounded wait ---------------------------

/// An embedder that blocks inside `embed` while the text contains "hog" until
/// released: the observable seam for "the gate is held across a hung embed".
struct GateHogEmbedder {
    started_tx: mpsc::Sender<()>,
    release_rx: Mutex<mpsc::Receiver<()>>,
}

impl Embedder for GateHogEmbedder {
    fn embed(&self, texts: &[String], _role: EmbedRole) -> RetrievalResult<Vec<Vec<f32>>> {
        if texts.iter().any(|text| text.contains("hog")) {
            let _ = self.started_tx.send(());
            let _ = self.release_rx.lock().expect("release receiver").recv();
        }
        Ok(texts.iter().map(|text| vector_for(text)).collect())
    }

    fn name(&self) -> String {
        EMBEDDER_IDENTITY.to_string()
    }
}

/// The bounded wait: a caller that cannot take the single-flight gate within
/// the bound degrades to the typed embed failure (the engine's lexical floor)
/// instead of stalling forever behind a hung embed. The wait never holds the
/// gate or the state lock, and never panics.
#[test]
fn a_hung_embed_degrades_the_waiting_caller_instead_of_stalling_it() {
    let dir = tempfile::tempdir().expect("temp dir");
    let (_state, store, _clock) = seeded_records(&dir, &[("r1", "hog content")]);
    let (hog_started_tx, hog_started_rx) = mpsc::channel();
    let (hog_release_tx, hog_release_rx) = mpsc::channel();
    let hog: Arc<dyn Embedder> = Arc::new(GateHogEmbedder {
        started_tx: hog_started_tx,
        release_rx: Mutex::new(hog_release_rx),
    });
    // A short gate bound so the test observes the timeout without waiting the
    // production interval; the production default stays the documented constant.
    let source = Arc::new(
        PersistentEmbeddingSource::open(Arc::clone(&store), Arc::clone(&hog))
            .with_embed_gate_timeout(Duration::from_millis(250)),
    );
    // The hog takes the gate and hangs inside the embed.
    let hog_handle = std::thread::spawn({
        let source = Arc::clone(&source);
        move || source.vectors(&[mem_id("r1")])
    });
    hog_started_rx
        .recv_timeout(Duration::from_secs(5))
        .expect("the hog embed starts and holds the gate");

    // The waiting caller: it misses r1, parks on the gate behind the hog, and
    // must degrade within the bound instead of stalling forever.
    let waiting_source = Arc::clone(&source);
    let (result_tx, result_rx) = mpsc::channel();
    std::thread::spawn(move || {
        let result = waiting_source.vectors(&[mem_id("r1")]);
        let _ = result_tx.send(result);
    });
    let waited = result_rx.recv_timeout(Duration::from_secs(5));
    // Always release the hog so the test cannot leak a blocked thread.
    hog_release_tx.send(()).expect("release the hog");
    hog_handle
        .join()
        .expect("the hog completes")
        .expect("the hog answers");

    let result = waited.expect(
        "the waiting caller degraded within the bound instead of stalling behind \
         the hung embed",
    );
    match result {
        Err(RetrievalError::EmbedderFailed(message)) => assert!(
            message.contains("gate") || message.contains("timed out"),
            "the typed failure names the bounded gate wait: {message}"
        ),
        other => panic!("the waiting caller degrades to the typed embed failure, got {other:?}"),
    }
}

/// The same bounded wait on the query-side single-flight gate: a hung query
/// embed degrades the waiting caller to the typed failure instead of stalling.
#[test]
fn a_hung_query_embed_degrades_the_waiting_caller_instead_of_stalling_it() {
    let (hog_started_tx, hog_started_rx) = mpsc::channel();
    let (hog_release_tx, hog_release_rx) = mpsc::channel();
    let hog: Arc<dyn Embedder> = Arc::new(GateHogEmbedder {
        started_tx: hog_started_tx,
        release_rx: Mutex::new(hog_release_rx),
    });
    let cached = Arc::new(
        CachedQueryEmbedder::new(Arc::clone(&hog))
            .with_embed_gate_timeout(Duration::from_millis(250)),
    );
    // The hog takes the query gate and hangs.
    let hog_handle = std::thread::spawn({
        let cached = Arc::clone(&cached);
        move || cached.embed(&["hog query".to_string()], EmbedRole::Query)
    });
    hog_started_rx
        .recv_timeout(Duration::from_secs(5))
        .expect("the hog query embed starts and holds the gate");

    let waiting_cached = Arc::clone(&cached);
    let (result_tx, result_rx) = mpsc::channel();
    std::thread::spawn(move || {
        let result = waiting_cached.embed(&["hog query".to_string()], EmbedRole::Query);
        let _ = result_tx.send(result);
    });
    let waited = result_rx.recv_timeout(Duration::from_secs(5));
    hog_release_tx.send(()).expect("release the hog");
    hog_handle
        .join()
        .expect("the hog completes")
        .expect("the hog answers");

    let result =
        waited.expect("the waiting query caller degraded within the bound instead of stalling");
    assert!(
        result.is_err(),
        "the waiting query caller degrades to the typed failure: {result:?}"
    );
}

#[test]
fn a_slow_healthy_query_can_populate_the_cache_for_waiters() {
    let (started_tx, started_rx) = mpsc::channel();
    let (release_tx, release_rx) = mpsc::channel();
    let cached = Arc::new(CachedQueryEmbedder::new(Arc::new(GateHogEmbedder {
        started_tx,
        release_rx: Mutex::new(release_rx),
    })));
    let first = Arc::clone(&cached);
    let owner = std::thread::spawn(move || first.embed(&["hog query".into()], EmbedRole::Query));
    started_rx.recv_timeout(Duration::from_secs(5)).unwrap();
    let release = std::thread::spawn(move || {
        std::thread::sleep(Duration::from_millis(850));
        release_tx.send(()).unwrap();
    });
    let result = cached.embed(&["hog query".into()], EmbedRole::Query);
    release.join().unwrap();
    let expected = owner.join().unwrap().unwrap();
    assert_eq!(result.unwrap(), expected);
    assert_eq!(
        cached
            .embed(&["hog query".into()], EmbedRole::Query)
            .unwrap(),
        expected
    );
}

// --- journal-dirty gate: the single-flight early return still persists when
// --- the journal is dirty, and a cardinality mismatch does not lose removals.

/// An embedder that returns one vector too few: the cardinality-mismatch seam.
struct ShortEmbedder;

impl Embedder for ShortEmbedder {
    fn embed(&self, texts: &[String], _role: EmbedRole) -> RetrievalResult<Vec<Vec<f32>>> {
        // Drop the trailing vector: the port contract refuses the mismatch.
        let mut vectors: Vec<Vec<f32>> = texts.iter().map(|text| vector_for(text)).collect();
        vectors.pop();
        Ok(vectors)
    }

    fn name(&self) -> String {
        EMBEDDER_IDENTITY.to_string()
    }
}

/// The cardinality-mismatch early return must not lose the journaled removals
/// (the same durability the embed-failure path already pins): the purged
/// record's removal survives so a reopened sidecar never serves it.
#[test]
fn removals_survive_the_cardinality_mismatch_early_return() {
    let dir = tempfile::tempdir().expect("temp dir");
    let (_state, store, _clock) =
        seeded_records(&dir, &[("r1", "alpha content"), ("r2", "beta content")]);
    // Warm r2 so it is cached, then purge it: r2 becomes a stale id whose
    // removal is journaled before the embed runs.
    let warm = Arc::new(CountingEmbedder::default());
    let warm_dyn: Arc<dyn Embedder> = warm.clone();
    {
        let source = PersistentEmbeddingSource::open(Arc::clone(&store), warm_dyn);
        source.vectors(&[mem_id("r2")]).expect("warm r2");
    }
    store
        .delete(
            &mem_id("r2"),
            Timestamp::from_millis(CREATED_MS + 5_000).expect("valid ts"),
        )
        .expect("purge r2");

    let short: Arc<dyn Embedder> = Arc::new(ShortEmbedder);
    let source = PersistentEmbeddingSource::open(Arc::clone(&store), Arc::clone(&short));
    let result = source.vectors(&[mem_id("r1"), mem_id("r2")]);
    assert!(
        result.is_err(),
        "the cardinality mismatch refuses the search as a typed error"
    );

    // The r2 removal must be durable despite the failed search.
    let journal_bytes = std::fs::read(journal_path(&dir)).expect("journal exists");
    let replay = rhizoma_vector::replay_journal(&journal_bytes).expect("journal replays");
    assert!(
        replay.cache.get(&mem_id("r2")).is_none(),
        "the r2 removal survived the cardinality-mismatch early return"
    );
}

// --- F6: the loopback harness distinguishes "skipped" from "measured" --------

#[test]
fn loopback_samples_reject_cold_or_warm_lexical_fallback() {
    let dir = tempfile::tempdir().unwrap();
    let (plain, store, _) = seeded_records(&dir, &[("r1", "servidor cache notas")]);
    let counter = Arc::new(CountingEmbedder::default());
    let semantic = expanded_state(&dir, &store, &counter);
    let hit = semantic.search("servidor cache", 1).unwrap();
    let fallback = plain.search("servidor cache", 1).unwrap();
    assert!(!fallback.results.is_empty());
    let calls = counter.calls();
    for skipped in [Some(0), Some(3), Some(5), None] {
        let mut events = Vec::new();
        let samples = loopback_samples(
            |i| {
                if Some(i) == skipped {
                    fallback.clone()
                } else {
                    hit.clone()
                }
            },
            |event| events.push(event),
        );
        assert_eq!(samples.is_some(), skipped.is_none());
        let count = skipped.unwrap_or(5) + 1;
        assert_eq!(events.len(), 2 * count);
        for (i, pair) in events.chunks_exact(2).enumerate() {
            assert_eq!(pair[0], format!("RZ_SAMPLE start index={i}"));
            let end = if Some(i) == skipped {
                "skipped"
            } else {
                "complete"
            };
            let prefix = format!("RZ_SAMPLE {end} index={i} elapsed_us=");
            pair[1]
                .strip_prefix(&prefix)
                .unwrap()
                .parse::<u128>()
                .unwrap();
        }
        assert_eq!(counter.calls(), calls);
    }
}

/// The discriminator tokens are exact, distinct and grep-stable: CI keys on
/// them, so a silent skip can never be mistaken for a measurement.
#[test]
fn the_loopback_harness_discriminator_is_machine_readable() {
    assert_eq!(
        loopback_harness_marker(false),
        "RZ_LOOPBACK_HARNESS: SKIP",
        "the skip token is the exact grep-stable string"
    );
    assert_eq!(
        loopback_harness_marker(true),
        "RZ_LOOPBACK_HARNESS: MEASURED",
        "the measured token is the exact grep-stable string"
    );
    assert_ne!(
        loopback_harness_marker(false),
        loopback_harness_marker(true),
        "the two branches carry distinct markers"
    );
}

/// End to end: the harness prints the machine-readable discriminator. When the
/// local inference server is down (the CI case) the nested run takes the SKIP
/// branch and must print the SKIP marker; when the server is up the nested run
/// would perform the full real measurement, which the normal suite must never
/// trigger, so this run defers and the MEASURED marker stays pinned by the
/// contract test above. Local behavior (exit code, numbers) is unchanged.
#[test]
fn the_loopback_harness_skip_branch_prints_the_discriminator() {
    if loopback_embed_reachable() {
        eprintln!(
            "note: the loopback server is reachable; deferring the nested harness run to \
             avoid triggering a real measurement (the MEASURED marker is pinned by \
             the_loopback_harness_discriminator_is_machine_readable)"
        );
        return;
    }
    let exe = std::env::current_exe().expect("test binary path");
    let output = std::process::Command::new(exe)
        .args([
            "--ignored",
            "--exact",
            "--nocapture",
            "measure_repeated_search_latency_loopback",
        ])
        .output()
        .expect("re-invoke the test binary");
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(
        output.status.success(),
        "the nested harness run succeeds: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(
        stdout.contains("RZ_LOOPBACK_HARNESS: SKIP"),
        "the SKIP branch prints the machine-readable discriminator: {stdout}"
    );
    assert!(
        !stdout.contains("RZ_LOOPBACK_HARNESS: MEASURED"),
        "the SKIP branch never claims a measurement: {stdout}"
    );
}
