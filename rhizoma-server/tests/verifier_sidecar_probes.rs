//! Independent verifier probes for T1 (S1) — derived from the spec, not from
//! the writer's test file. Each probe pins one spec-derived behaviour through
//! the public interface.

use std::sync::Arc;
use std::sync::atomic::{AtomicI64, AtomicUsize, Ordering};

use rhizoma_domain::{
    AgentId, Clock, EpisodicBody, KindBody, MemoryId, MemoryKind, MemoryRecord, RhizomaSettings,
    Scope, SourceRef, Timestamp,
};
use rhizoma_observability::{InMemorySink, ObservabilityConfig, ObserverHandle};
use rhizoma_retrieval::{EmbedRole, Embedder, RetrievalResult, RuleId, VectorSource};
use rhizoma_server::providers::{
    CachedQueryEmbedder, PersistentEmbeddingSource, compose_retrieval_providers,
};
use rhizoma_server::state::StoreRecordProvider;
use rhizoma_server::{AppParts, AppState, RetrievalProviders};
use rhizoma_storage::{Store, StoreConfig};
use tempfile::TempDir;

const AGENT: &str = "local";
const CREATED_MS: i64 = 1_600_000_000_000;

fn agent(raw: &str) -> AgentId {
    AgentId::new(raw).expect("valid agent id")
}
fn mem_id(raw: &str) -> MemoryId {
    MemoryId::new(raw).expect("valid memory id")
}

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

/// Independent counting embedder (verifier's own; deterministic vectors).
#[derive(Default)]
struct CountingEmbedder {
    calls: AtomicUsize,
    texts: AtomicUsize,
}
impl CountingEmbedder {
    fn calls(&self) -> usize {
        self.calls.load(Ordering::SeqCst)
    }
    fn texts(&self) -> usize {
        self.texts.load(Ordering::SeqCst)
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
        self.texts.fetch_add(texts.len(), Ordering::SeqCst);
        Ok(texts.iter().map(|text| vector_for(text)).collect())
    }
    fn name(&self) -> String {
        "verifier-counting".to_string()
    }
}

fn seed(dir: &TempDir, records: &[(&str, &str)]) -> (Arc<AppState>, Arc<Store>, Arc<ManualClock>) {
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

fn compose_semantic(
    dir: &TempDir,
    store: Arc<Store>,
    embedder: Arc<dyn Embedder>,
) -> Arc<AppState> {
    let observer = ObserverHandle::from_sink(ObservabilityConfig::default(), InMemorySink::new(16))
        .expect("valid observer config");
    AppState::compose(AppParts {
        store: Arc::clone(&store),
        settings: RhizomaSettings::default(),
        clock: Arc::new(ManualClock::new()),
        observer,
        providers: RetrievalProviders {
            records: Arc::new(StoreRecordProvider::new(Arc::clone(&store))),
            embedder: Some(Arc::clone(&embedder)),
            reranker: None,
            vectors: Some(Arc::new(PersistentEmbeddingSource::open(
                Arc::clone(&store),
                Arc::clone(&embedder),
            ))),
            graph: None,
            capabilities: rhizoma_retrieval::Capabilities {
                embedder: rhizoma_domain::CapabilityState::Available,
                reranker: rhizoma_domain::CapabilityState::Unavailable,
                graph: rhizoma_domain::CapabilityState::Unavailable,
                vectors: rhizoma_domain::CapabilityState::Available,
                temporal_fields: rhizoma_domain::CapabilityState::Unavailable,
            },
        },
        local_agent: agent(AGENT),
        backups_dir: dir.path().join("backups"),
    })
}

fn store_bytes(path: &std::path::Path) -> Vec<u8> {
    std::fs::read(path).expect("store file readable")
}

fn snapshot_path(dir: &TempDir) -> std::path::PathBuf {
    dir.path().join("store.sqlite3.embeddings.rzcs")
}
fn journal_path(dir: &TempDir) -> std::path::PathBuf {
    dir.path().join("store.sqlite3.embeddings.rzjc")
}

/// P1: repeated identical search performs zero embed computations; a different
/// query over the same pool embeds only the query; the canonical store file is
/// byte-identical across all searches (sidecar writes never touch the store).
#[test]
fn probe_p1_repeated_search_zero_recompute_store_bytes_unchanged() {
    let dir = tempfile::tempdir().expect("temp dir");
    let (_state, store, _clock) = seed(
        &dir,
        &[
            ("r1", "the cache server restarts after the upgrade"),
            ("r2", "graph database migration notes for the wiki"),
        ],
    );
    let counting = Arc::new(CountingEmbedder::default());
    let counting_dyn: Arc<dyn Embedder> = counting.clone();
    let embedder: Arc<dyn Embedder> = Arc::new(CachedQueryEmbedder::new(Arc::clone(&counting_dyn)));
    let state = compose_semantic(&dir, Arc::clone(&store), embedder);
    let before = store_bytes(&dir.path().join("store.sqlite3"));

    let first = state.search("cache server", 10).expect("first search");
    let calls_after_first = counting.calls();
    let texts_after_first = counting.texts();
    assert!(calls_after_first >= 2, "first search embeds query + pool");

    let second = state.search("cache server", 10).expect("second search");
    assert_eq!(
        counting.calls(),
        calls_after_first,
        "repeated identical search: zero embed computations"
    );
    assert_eq!(counting.texts(), texts_after_first, "no text re-embedded");
    assert!(second.results.iter().any(|hit| hit.semantic_score > 0.0));
    assert_ne!(second.plan_trace.rule_id, RuleId::R0);

    // A different query may bring a new candidate pool; its repeat must still
    // perform zero embedding computations.
    let _third = state.search("migration", 10).expect("third search");
    let calls_after_third = counting.calls();
    assert!(
        calls_after_third > calls_after_first,
        "the new query embeds something"
    );
    let _fourth = state
        .search("migration", 10)
        .expect("repeat of third search");
    assert_eq!(
        counting.calls(),
        calls_after_third,
        "a repeated identical search (any query) performs zero embed computations"
    );

    assert_eq!(
        store_bytes(&dir.path().join("store.sqlite3")),
        before,
        "the canonical store file is byte-identical after searches"
    );
    assert!(!first.results.is_empty());
}

/// P2: journal-only sidecar (below the compaction threshold) survives a reopen
/// with zero embed calls — the writer's reopen test only exercised the
/// compacted-snapshot path (70 records).
#[test]
fn probe_p2_journal_only_sidecar_survives_reopen() {
    let dir = tempfile::tempdir().expect("temp dir");
    let (_state, store, _clock) = seed(
        &dir,
        &[
            ("r1", "alpha content"),
            ("r2", "beta content"),
            ("r3", "gamma content"),
        ],
    );
    let counting = Arc::new(CountingEmbedder::default());
    let counting_dyn: Arc<dyn Embedder> = counting.clone();
    let ids = [mem_id("r1"), mem_id("r2"), mem_id("r3")];
    let first = {
        let source = PersistentEmbeddingSource::open(Arc::clone(&store), Arc::clone(&counting_dyn));
        source.vectors(&ids).expect("cold path")
    };
    assert_eq!(counting.calls(), 1);
    assert!(
        journal_path(&dir).exists(),
        "journal sidecar exists below the threshold"
    );
    assert!(
        !snapshot_path(&dir).exists(),
        "no snapshot yet (journal-only path)"
    );
    let reopened = Arc::new(CountingEmbedder::default());
    let reopened_dyn: Arc<dyn Embedder> = reopened.clone();
    let source = PersistentEmbeddingSource::open(Arc::clone(&store), Arc::clone(&reopened_dyn));
    let second = source.vectors(&ids).expect("reopened warm path");
    assert_eq!(second, first);
    assert_eq!(
        reopened.calls(),
        0,
        "journal-only sidecar replays with zero embed calls"
    );
}

/// P3: missing, truncated and empty sidecars all degrade to a recompute and
/// never surface an error (the writer only tested garbage-overwrite).
#[test]
fn probe_p3_missing_truncated_empty_sidecar_degrade() {
    let dir = tempfile::tempdir().expect("temp dir");
    let (_state, store, _clock) = seed(&dir, &[("r1", "alpha content"), ("r2", "beta content")]);
    let ids = [mem_id("r1"), mem_id("r2")];

    // (a) missing sidecar: nothing was ever written.
    let counting = Arc::new(CountingEmbedder::default());
    let counting_dyn: Arc<dyn Embedder> = counting.clone();
    let source = PersistentEmbeddingSource::open(Arc::clone(&store), Arc::clone(&counting_dyn));
    let first = source.vectors(&ids).expect("missing sidecar answers");
    assert_eq!(counting.calls(), 1);

    // (b) truncated journal: cut the last frame in half.
    let journal = journal_path(&dir);
    let bytes = std::fs::read(&journal).expect("journal exists");
    assert!(bytes.len() > 8);
    std::fs::write(&journal, &bytes[..bytes.len() - 3]).expect("truncate journal");
    let truncated = Arc::new(CountingEmbedder::default());
    let truncated_dyn: Arc<dyn Embedder> = truncated.clone();
    let source = PersistentEmbeddingSource::open(Arc::clone(&store), Arc::clone(&truncated_dyn));
    let second = source
        .vectors(&ids)
        .expect("truncated journal never errors");
    assert_eq!(second, first, "degraded recompute reproduces the vectors");
    assert!(truncated.calls() <= 1, "at most one recompute batch");

    // (c) empty sidecar files.
    std::fs::write(snapshot_path(&dir), []).expect("empty snapshot");
    std::fs::write(&journal, []).expect("empty journal");
    let empty = Arc::new(CountingEmbedder::default());
    let empty_dyn: Arc<dyn Embedder> = empty.clone();
    let source = PersistentEmbeddingSource::open(Arc::clone(&store), Arc::clone(&empty_dyn));
    let third = source.vectors(&ids).expect("empty sidecar never errors");
    assert_eq!(third, first);
    assert_eq!(empty.calls(), 1, "empty sidecar degrades to a recompute");
}

/// P4: a record edit invalidates its cached vector (no stale serve) AND the
/// invalidation persists across a reopen.
#[test]
fn probe_p4_edit_invalidates_and_persists_invalidation() {
    let dir = tempfile::tempdir().expect("temp dir");
    let (state, store, clock) = seed(&dir, &[("r1", "alpha content"), ("r2", "beta content")]);
    let counting = Arc::new(CountingEmbedder::default());
    let counting_dyn: Arc<dyn Embedder> = counting.clone();
    let source = PersistentEmbeddingSource::open(Arc::clone(&store), Arc::clone(&counting_dyn));
    let ids = [mem_id("r1"), mem_id("r2")];
    let first = source.vectors(&ids).expect("cold");
    assert_eq!(counting.calls(), 1);

    clock.advance_to(CREATED_MS + 9_000);
    state
        .write_record(record("r1", "totally different content about parsers"))
        .expect("edit");
    let second = source.vectors(&ids).expect("after edit");
    assert_eq!(counting.calls(), 2, "only the edited record re-embeds");
    assert_eq!(counting.texts(), 3);
    assert_ne!(
        second[0].vector, first[0].vector,
        "no stale serve after edit"
    );
    assert_eq!(second[1].vector, first[1].vector);

    // The invalidation must survive a reopen: the persisted sidecar must not
    // still serve the pre-edit vector.
    let reopened = Arc::new(CountingEmbedder::default());
    let reopened_dyn: Arc<dyn Embedder> = reopened.clone();
    let source = PersistentEmbeddingSource::open(Arc::clone(&store), Arc::clone(&reopened_dyn));
    let third = source.vectors(&ids).expect("reopened after edit");
    assert_eq!(
        third[0].vector, second[0].vector,
        "post-edit vector persisted"
    );
    assert_ne!(
        third[0].vector, first[0].vector,
        "pre-edit vector never resurfaces"
    );
    assert_eq!(third[1].vector, first[1].vector);
    assert_eq!(
        reopened.calls(),
        0,
        "persisted state replays with zero calls"
    );

    // Canonical content is the edited one.
    let rec = store
        .get(&mem_id("r1"), None)
        .expect("get")
        .expect("present");
    assert_eq!(rec.content, "totally different content about parsers");
}

/// P5: the sidecar is derived/disposable — deleting both sidecar files leaves
/// the canonical store byte-identical and searches still work (recompute).
#[test]
fn probe_p5_sidecar_disposable_store_intact() {
    let dir = tempfile::tempdir().expect("temp dir");
    let (_state, store, _clock) = seed(&dir, &[("r1", "alpha content"), ("r2", "beta content")]);
    let store_file = dir.path().join("store.sqlite3");
    let before = store_bytes(&store_file);

    let counting = Arc::new(CountingEmbedder::default());
    let counting_dyn: Arc<dyn Embedder> = counting.clone();
    let state = compose_semantic(&dir, Arc::clone(&store), counting_dyn);
    let first = state.search("alpha", 10).expect("search creates sidecar");
    assert!(snapshot_path(&dir).exists() || journal_path(&dir).exists());
    assert_eq!(
        store_bytes(&store_file),
        before,
        "store untouched by sidecar writes"
    );

    std::fs::remove_file(snapshot_path(&dir)).ok();
    std::fs::remove_file(journal_path(&dir)).ok();
    assert!(!snapshot_path(&dir).exists());
    assert!(!journal_path(&dir).exists());
    assert_eq!(
        store_bytes(&store_file),
        before,
        "deleting sidecars leaves store bytes"
    );

    let reopened = Arc::new(CountingEmbedder::default());
    let reopened_dyn: Arc<dyn Embedder> = reopened.clone();
    let source = PersistentEmbeddingSource::open(Arc::clone(&store), Arc::clone(&reopened_dyn));
    let ids = [mem_id("r1"), mem_id("r2")];
    let vectors = source
        .vectors(&ids)
        .expect("searches still work after deletion");
    assert_eq!(vectors.len(), 2);
    assert_eq!(reopened.calls(), 1, "deleted sidecar degrades to recompute");
    let second = state.search("alpha", 10).expect("search still answers");
    assert!(!second.results.is_empty());
    assert!(!first.results.is_empty());
    assert_eq!(store_bytes(&store_file), before, "store bytes still intact");
}

/// P6: a changed embedding-function identity never serves a stale hit.
#[test]
fn probe_p6_identity_change_invalidates() {
    let dir = tempfile::tempdir().expect("temp dir");
    let (_state, store, _clock) = seed(&dir, &[("r1", "alpha content")]);
    let counting = Arc::new(CountingEmbedder::default());
    let counting_dyn: Arc<dyn Embedder> = counting.clone();
    let ids = [mem_id("r1")];
    {
        let source = PersistentEmbeddingSource::open_with_identity(
            Arc::clone(&store),
            Arc::clone(&counting_dyn),
            "model-a".to_string(),
        );
        source.vectors(&ids).expect("cold under model-a");
    }
    let other = Arc::new(CountingEmbedder::default());
    let other_dyn: Arc<dyn Embedder> = other.clone();
    let source = PersistentEmbeddingSource::open_with_identity(
        Arc::clone(&store),
        Arc::clone(&other_dyn),
        "model-b".to_string(),
    );
    let vectors = source.vectors(&ids).expect("model-b answers");
    assert_eq!(vectors.len(), 1);
    assert_eq!(
        other.calls(),
        1,
        "a different identity recomputes, never serves a stale hit"
    );
}

/// P7: the keyword floor is unchanged — default settings compose keyword-only
/// and no sidecar file is ever created on the floor path.
#[test]
fn probe_p7_keyword_floor_unchanged_no_sidecar() {
    let dir = tempfile::tempdir().expect("temp dir");
    let (_state, store, _clock) = seed(&dir, &[("r1", "alpha content")]);
    let providers = compose_retrieval_providers(Arc::clone(&store), &RhizomaSettings::default());
    assert!(providers.embedder.is_none(), "floor has no embedder");
    assert!(providers.vectors.is_none(), "floor has no vector source");
    let observer = ObserverHandle::from_sink(ObservabilityConfig::default(), InMemorySink::new(16))
        .expect("valid observer config");
    let state = AppState::compose(AppParts {
        store,
        settings: RhizomaSettings::default(),
        clock: Arc::new(ManualClock::new()),
        observer,
        providers,
        local_agent: agent(AGENT),
        backups_dir: dir.path().join("backups"),
    });
    let result = state.search("alpha", 10).expect("floor search answers");
    assert!(!result.results.is_empty());
    assert_eq!(result.plan_trace.rule_id, RuleId::R0, "floor records R0");
    assert!(
        !snapshot_path(&dir).exists(),
        "floor never writes a snapshot"
    );
    assert!(!journal_path(&dir).exists(), "floor never writes a journal");
}

/// P8: the query cache is bounded — after exceeding 256 distinct queries it
/// clears as a whole and keeps answering (disposable session cache).
#[test]
fn probe_p8_query_cache_bounded() {
    let counting = Arc::new(CountingEmbedder::default());
    let counting_dyn: Arc<dyn Embedder> = counting.clone();
    let cached = CachedQueryEmbedder::new(Arc::clone(&counting_dyn));
    for index in 0..257 {
        let text = format!("query number {index}");
        cached
            .embed(&[text], EmbedRole::Query)
            .expect("query answers");
    }
    assert_eq!(counting.calls(), 257, "every distinct query embedded once");
    // Overflow cleared the cache before the last batch, so the final query
    // survives; an early query was cleared and re-embeds.
    let last = cached
        .embed(&["query number 256".to_string()], EmbedRole::Query)
        .expect("surviving query answers");
    assert_eq!(last.len(), 1);
    assert_eq!(counting.calls(), 257, "the surviving query is a cache hit");
    let early = cached
        .embed(&["query number 0".to_string()], EmbedRole::Query)
        .expect("cleared query re-embeds");
    assert_eq!(early.len(), 1);
    assert_eq!(counting.calls(), 258, "the cleared query re-embeds once");
}

/// Debug harness: print every embed call (role + texts) across two identical
/// searches to locate the extra computation.
#[test]
fn probe_debug_two_identical_searches() {
    let dir = tempfile::tempdir().expect("temp dir");
    let (_state, store, _clock) = seed(
        &dir,
        &[
            ("r1", "the cache server restarts after the upgrade"),
            ("r2", "graph database migration notes for the wiki"),
        ],
    );
    let log = Arc::new(std::sync::Mutex::new(Vec::<String>::new()));
    struct LoggingEmbedder {
        log: Arc<std::sync::Mutex<Vec<String>>>,
    }
    impl Embedder for LoggingEmbedder {
        fn embed(&self, texts: &[String], role: EmbedRole) -> RetrievalResult<Vec<Vec<f32>>> {
            self.log
                .lock()
                .unwrap()
                .push(format!("{role:?} {:?}", texts));
            Ok(texts.iter().map(|t| vector_for(t)).collect())
        }
        fn name(&self) -> String {
            "logging".to_string()
        }
    }
    let logger = Arc::new(LoggingEmbedder {
        log: Arc::clone(&log),
    });
    let logger_dyn: Arc<dyn Embedder> = logger.clone();
    let cached: Arc<dyn Embedder> = Arc::new(CachedQueryEmbedder::new(Arc::clone(&logger_dyn)));
    let state = compose_semantic(&dir, Arc::clone(&store), Arc::clone(&cached));
    let _first = state.search("cache server", 10).expect("first");
    let after_first = log.lock().unwrap().len();
    let _second = state.search("cache server", 10).expect("second");
    let all = log.lock().unwrap().clone();
    println!("calls after first search: {after_first}");
    for (index, entry) in all.iter().enumerate() {
        let marker = if index < after_first {
            "FIRST "
        } else {
            "SECOND"
        };
        println!("{marker} [{index}] {entry}");
    }
}

/// Debug harness 2: a different query after a warm pool — what gets embedded?
#[test]
fn probe_debug_different_query_warm_pool() {
    let dir = tempfile::tempdir().expect("temp dir");
    let (_state, store, _clock) = seed(
        &dir,
        &[
            ("r1", "the cache server restarts after the upgrade"),
            ("r2", "graph database migration notes for the wiki"),
        ],
    );
    let log = Arc::new(std::sync::Mutex::new(Vec::<String>::new()));
    struct LoggingEmbedder {
        log: Arc<std::sync::Mutex<Vec<String>>>,
    }
    impl Embedder for LoggingEmbedder {
        fn embed(&self, texts: &[String], role: EmbedRole) -> RetrievalResult<Vec<Vec<f32>>> {
            self.log
                .lock()
                .unwrap()
                .push(format!("{role:?} {:?}", texts));
            Ok(texts.iter().map(|t| vector_for(t)).collect())
        }
        fn name(&self) -> String {
            "logging".to_string()
        }
    }
    let logger = Arc::new(LoggingEmbedder {
        log: Arc::clone(&log),
    });
    let logger_dyn: Arc<dyn Embedder> = logger.clone();
    let cached: Arc<dyn Embedder> = Arc::new(CachedQueryEmbedder::new(Arc::clone(&logger_dyn)));
    let state = compose_semantic(&dir, Arc::clone(&store), cached);
    let _first = state.search("cache server", 10).expect("first");
    let after_first = log.lock().unwrap().len();
    let _second = state.search("cache server", 10).expect("second");
    let after_second = log.lock().unwrap().len();
    let _third = state.search("migration", 10).expect("third");
    let all = log.lock().unwrap().clone();
    println!("after first: {after_first}, after second: {after_second}");
    for (index, entry) in all.iter().enumerate() {
        let marker = if index < after_first {
            "FIRST "
        } else if index < after_second {
            "SECOND"
        } else {
            "THIRD "
        };
        println!("{marker} [{index}] {entry}");
    }
}
