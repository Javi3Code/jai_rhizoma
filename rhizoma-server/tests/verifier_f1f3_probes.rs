//! Independent verifier probes for commit 4155a21 (F1-F3 / A1), derived from
//! the request rather than the writer's tests. Scratch-only; not committed.

use std::sync::Arc;
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::mpsc;
use std::thread;
use std::time::{Duration, Instant};

use rhizoma_domain::{
    AgentId, Clock, EpisodicBody, KindBody, MemoryId, MemoryKind, MemoryRecord, Scope, SourceRef,
    Timestamp,
};
use rhizoma_observability::{InMemorySink, ObservabilityConfig, ObserverHandle};
use rhizoma_retrieval::{EmbedRole, Embedder, RetrievalError, RetrievalResult, VectorSource};
use rhizoma_server::providers::PersistentEmbeddingSource;
use rhizoma_server::{AppParts, AppState, RetrievalProviders};
use rhizoma_storage::{Store, StoreConfig};
use rhizoma_vector::replay_journal;
use tempfile::TempDir;

const AGENT: &str = "local";
const CREATED_MS: i64 = 1_600_000_000_000;
const EMBEDDER_IDENTITY: &str = "verifier-probe-embedder";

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

fn seeded(dir: &TempDir, records: &[(&str, &str)]) -> (Arc<AppState>, Arc<Store>, Arc<FixedClock>) {
    let store = Arc::new(
        Store::open(dir.path().join("store.sqlite3"), StoreConfig::default()).expect("store opens"),
    );
    let observer = ObserverHandle::from_sink(ObservabilityConfig::default(), InMemorySink::new(16))
        .expect("valid observer config");
    let clock = Arc::new(FixedClock);
    let clock_dyn: Arc<dyn Clock> = clock.clone();
    let state = AppState::compose(AppParts {
        store: Arc::clone(&store),
        settings: rhizoma_domain::RhizomaSettings::default(),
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

fn vector_for(text: &str) -> Vec<f32> {
    let mut vector = Vec::with_capacity(4);
    for index in 0..4 {
        let byte = text.as_bytes().get(index).copied().unwrap_or(7);
        vector.push(f32::from(byte) / 255.0 + 0.1);
    }
    vector
}

#[derive(Default)]
struct CountingEmbedder {
    calls: AtomicUsize,
}

impl CountingEmbedder {
    fn calls(&self) -> usize {
        self.calls.load(Ordering::SeqCst)
    }
}

impl Embedder for CountingEmbedder {
    fn embed(&self, texts: &[String], _role: EmbedRole) -> RetrievalResult<Vec<Vec<f32>>> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        Ok(texts.iter().map(|text| vector_for(text)).collect())
    }

    fn name(&self) -> String {
        EMBEDDER_IDENTITY.to_string()
    }
}

/// Blocks inside `embed` while the text contains "block" until released.
struct BlockEmbedder {
    started_tx: mpsc::Sender<()>,
    release_rx: Mutex<mpsc::Receiver<()>>,
}

impl Embedder for BlockEmbedder {
    fn embed(&self, texts: &[String], _role: EmbedRole) -> RetrievalResult<Vec<Vec<f32>>> {
        if texts.iter().any(|text| text.contains("block")) {
            let _ = self.started_tx.send(());
            let _ = self.release_rx.lock().expect("release receiver").recv();
        }
        Ok(texts.iter().map(|text| vector_for(text)).collect())
    }

    fn name(&self) -> String {
        EMBEDDER_IDENTITY.to_string()
    }
}

/// Fails the first batch containing "fail", succeeds afterwards.
#[derive(Default)]
struct FailOnceEmbedder {
    failed: AtomicUsize,
}

impl Embedder for FailOnceEmbedder {
    fn embed(&self, texts: &[String], _role: EmbedRole) -> RetrievalResult<Vec<Vec<f32>>> {
        if texts.iter().any(|text| text.contains("fail"))
            && self.failed.fetch_add(1, Ordering::SeqCst) == 0
        {
            return Err(RetrievalError::EmbedderFailed(
                "injected embed failure".to_string(),
            ));
        }
        Ok(texts.iter().map(|text| vector_for(text)).collect())
    }

    fn name(&self) -> String {
        EMBEDDER_IDENTITY.to_string()
    }
}

/// NaN vector for the text containing "nan".
struct NanEmbedder;

impl Embedder for NanEmbedder {
    fn embed(&self, texts: &[String], _role: EmbedRole) -> RetrievalResult<Vec<Vec<f32>>> {
        Ok(texts
            .iter()
            .map(|text| {
                if text.contains("nan") {
                    vec![f32::NAN; 4]
                } else {
                    vector_for(text)
                }
            })
            .collect())
    }

    fn name(&self) -> String {
        EMBEDDER_IDENTITY.to_string()
    }
}

/// Blocks inside `event` while a WARN is emitted: the observable seam for
/// "the warning is not emitted under the state lock" (F2).
struct BlockingWarnSubscriber {
    entered_tx: mpsc::Sender<()>,
    release_rx: Mutex<mpsc::Receiver<()>>,
}

impl tracing::Subscriber for BlockingWarnSubscriber {
    fn enabled(&self, _metadata: &tracing::Metadata<'_>) -> bool {
        true
    }

    fn new_span(&self, _attrs: &tracing::span::Attributes<'_>) -> tracing::span::Id {
        tracing::span::Id::from_u64(1)
    }

    fn record(&self, _span: &tracing::span::Id, _values: &tracing::span::Record<'_>) {}

    fn record_follows_from(&self, _span: &tracing::span::Id, _follows: &tracing::span::Id) {}

    fn event(&self, event: &tracing::Event<'_>) {
        if *event.metadata().level() == tracing::Level::WARN {
            let _ = self.entered_tx.send(());
            let _ = self.release_rx.lock().expect("release receiver").recv();
        }
    }

    fn enter(&self, _span: &tracing::span::Id) {}

    fn exit(&self, _span: &tracing::span::Id) {}
}

/// Outer scoped subscriber so the callsite interest is rebuilt (the pattern
/// the hardening burst test uses).
struct NoopSubscriber;

impl tracing::Subscriber for NoopSubscriber {
    fn enabled(&self, _metadata: &tracing::Metadata<'_>) -> bool {
        true
    }

    fn new_span(&self, _attrs: &tracing::span::Attributes<'_>) -> tracing::span::Id {
        tracing::span::Id::from_u64(1)
    }

    fn record(&self, _span: &tracing::span::Id, _values: &tracing::span::Record<'_>) {}

    fn record_follows_from(&self, _span: &tracing::span::Id, _follows: &tracing::span::Id) {}

    fn event(&self, _event: &tracing::Event<'_>) {}

    fn enter(&self, _span: &tracing::span::Id) {}

    fn exit(&self, _span: &tracing::span::Id) {}
}

fn journal_path(dir: &TempDir) -> std::path::PathBuf {
    dir.path().join("store.sqlite3.embeddings.rzjc")
}

fn snapshot_path(dir: &TempDir) -> std::path::PathBuf {
    dir.path().join("store.sqlite3.embeddings.rzcs")
}

/// Any sidecar temp leftover (journal or snapshot).
fn temp_leftovers(dir: &TempDir) -> Vec<String> {
    std::fs::read_dir(dir.path())
        .expect("read dir")
        .filter_map(|entry| entry.ok())
        .map(|entry| entry.file_name().to_string_lossy().into_owned())
        .filter(|name| name.starts_with("store.sqlite3.embeddings.") && name.contains(".tmp."))
        .collect()
}

// --- F1/A4, independent failure mode: the SNAPSHOT write fails during a
// --- compaction triggered by a 70-record batch (journal write succeeds).

#[test]
fn vp_f1_failed_snapshot_compaction_reclaims_its_temp() {
    let dir = tempfile::tempdir().expect("temp dir");
    let owned: Vec<(String, String)> = (0..70)
        .map(|index| (format!("r{index}"), format!("content {index}")))
        .collect();
    let refs: Vec<(&str, &str)> = owned
        .iter()
        .map(|(id, content)| (id.as_str(), content.as_str()))
        .collect();
    let (_state, store, _clock) = seeded(&dir, &refs);
    // The snapshot path is a directory: the compaction snapshot write fails
    // at the rename (the temp write itself succeeds).
    std::fs::create_dir(snapshot_path(&dir)).expect("snapshot path as directory");
    let counting = Arc::new(CountingEmbedder::default());
    let counting_dyn: Arc<dyn Embedder> = counting.clone();
    let source = PersistentEmbeddingSource::open(Arc::clone(&store), counting_dyn);
    let ids: Vec<MemoryId> = (0..70).map(|index| mem_id(&format!("r{index}"))).collect();
    let entries = source
        .vectors(&ids)
        .expect("a persistence failure never fails the search");
    assert_eq!(entries.len(), 70);
    // 70 journal ops >= the compaction threshold: the snapshot write failed.
    assert_eq!(source.stats().persistence_failures, 1);
    let leftovers = temp_leftovers(&dir);
    assert!(
        leftovers.is_empty(),
        "the failed snapshot write reclaimed its temp: {leftovers:?}"
    );
}

// --- F1/A4: repeated failed journal persists through fresh sources leave no
// --- leftovers (independent of the writer's single-source loop).

#[test]
fn vp_f1_repeated_failed_journal_persists_leave_no_leftovers() {
    let dir = tempfile::tempdir().expect("temp dir");
    let owned: Vec<(String, String)> = (0..8)
        .map(|index| (format!("x{index}"), format!("alpha {index}")))
        .collect();
    let refs: Vec<(&str, &str)> = owned
        .iter()
        .map(|(id, content)| (id.as_str(), content.as_str()))
        .collect();
    let (_state, store, _clock) = seeded(&dir, &refs);
    std::fs::create_dir(journal_path(&dir)).expect("journal path as directory");
    for index in 0..8 {
        let counting = Arc::new(CountingEmbedder::default());
        let counting_dyn: Arc<dyn Embedder> = counting.clone();
        let source = PersistentEmbeddingSource::open(Arc::clone(&store), counting_dyn);
        source
            .vectors(&[mem_id(&format!("x{index}"))])
            .expect("a persistence failure never fails the search");
    }
    let leftovers = temp_leftovers(&dir);
    assert!(
        leftovers.is_empty(),
        "repeated failed persists reclaimed every temp: {leftovers:?}"
    );
}

// --- F2: a warm hit is served while a slow embed is in flight.

#[test]
fn vp_f2_warm_hit_served_while_slow_embed_in_flight() {
    let dir = tempfile::tempdir().expect("temp dir");
    let (_state, store, _clock) = seeded(&dir, &[("r1", "warm content"), ("r2", "block content")]);
    // Warm r1 through a first source so the second source loads it as a hit.
    {
        let warm = Arc::new(CountingEmbedder::default());
        let warm_dyn: Arc<dyn Embedder> = warm.clone();
        let source = PersistentEmbeddingSource::open(Arc::clone(&store), warm_dyn);
        source.vectors(&[mem_id("r1")]).expect("warm r1");
    }
    let (started_tx, started_rx) = mpsc::channel();
    let (release_tx, release_rx) = mpsc::channel();
    let blocker: Arc<dyn Embedder> = Arc::new(BlockEmbedder {
        started_tx,
        release_rx: Mutex::new(release_rx),
    });
    let source = Arc::new(PersistentEmbeddingSource::open(
        Arc::clone(&store),
        Arc::clone(&blocker),
    ));
    let source_for_hog = Arc::clone(&source);
    let hog = thread::spawn(move || source_for_hog.vectors(&[mem_id("r2")]));
    started_rx
        .recv_timeout(Duration::from_secs(5))
        .expect("the slow embed starts");
    let started = Instant::now();
    let entries = source
        .vectors(&[mem_id("r1")])
        .expect("the warm search answers");
    let elapsed = started.elapsed();
    assert_eq!(entries.len(), 1);
    assert!(
        elapsed < Duration::from_secs(2),
        "the warm hit was served while the slow embed was in flight: {elapsed:?}"
    );
    release_tx.send(()).expect("release the slow embed");
    hog.join()
        .expect("the hog completes")
        .expect("the hog answers");
}

// --- F2: the once-per-burst persistence warning is emitted outside the state
// --- lock: a full warm search completes while the warn subscriber blocks.

#[test]
fn vp_f2_persistence_warn_does_not_block_a_search() {
    let dir = tempfile::tempdir().expect("temp dir");
    let (_state, store, _clock) = seeded(&dir, &[("r1", "warm content"), ("r2", "miss content")]);
    {
        let warm = Arc::new(CountingEmbedder::default());
        let warm_dyn: Arc<dyn Embedder> = warm.clone();
        let source = PersistentEmbeddingSource::open(Arc::clone(&store), warm_dyn);
        source.vectors(&[mem_id("r1")]).expect("warm r1");
    }
    // Make every sidecar write fail WITHOUT hiding the warm entry: the store
    // directory becomes read-only, so the temp write fails, while the already
    // persisted sidecar files stay readable (the warm hit loads).
    std::fs::set_permissions(
        dir.path(),
        std::os::unix::fs::PermissionsExt::from_mode(0o555),
    )
    .expect("store directory read-only");
    let counting = Arc::new(CountingEmbedder::default());
    let counting_dyn: Arc<dyn Embedder> = counting.clone();
    let source = Arc::new(PersistentEmbeddingSource::open(
        Arc::clone(&store),
        counting_dyn,
    ));
    let (entered_tx, entered_rx) = mpsc::channel();
    let (release_tx, release_rx) = mpsc::channel();
    let blocking = BlockingWarnSubscriber {
        entered_tx,
        release_rx: Mutex::new(release_rx),
    };
    let source_for_warn = Arc::clone(&source);
    let warn_handle = thread::spawn(move || {
        tracing::subscriber::with_default(NoopSubscriber, || {
            tracing::subscriber::with_default(blocking, || {
                let _ = source_for_warn.vectors(&[mem_id("r2")]);
            });
        });
    });
    entered_rx
        .recv_timeout(Duration::from_secs(5))
        .expect("the persistence warning is emitted");
    // The search runs on its own thread with a bounded wait: at the baseline
    // (warning under the state lock) it would block forever, and the probe
    // must FAIL, not hang.
    let source_for_search = Arc::clone(&source);
    let (done_tx, done_rx) = mpsc::channel();
    thread::spawn(move || {
        let started = Instant::now();
        let result = source_for_search.vectors(&[mem_id("r1")]);
        let _ = done_tx.send((result, started.elapsed()));
    });
    let (result, elapsed) = done_rx
        .recv_timeout(Duration::from_secs(5))
        .expect(
            "the warm search completed while the warning subscriber was blocked              (the state lock is not held across the warning emission)",
        );
    let entries = result.expect("the warm search answers");
    assert_eq!(entries.len(), 1);
    assert!(
        elapsed < Duration::from_secs(2),
        "the search completed while the warning subscriber was blocked: {elapsed:?}"
    );
    release_tx.send(()).expect("release the warn subscriber");
    warn_handle.join().expect("the warn thread completes");
    std::fs::set_permissions(
        dir.path(),
        std::os::unix::fs::PermissionsExt::from_mode(0o755),
    )
    .expect("restore store directory permissions");
}

// --- F3/A2: removal durability through the REOPEN path after an embed-failure
// --- early return: the purged record is not served and not re-embedded, and
// --- the journaled Remove frame survived on disk.

#[test]
fn vp_f3_removal_durable_via_reopen_after_embed_failure() {
    let dir = tempfile::tempdir().expect("temp dir");
    let (_state, store, _clock) = seeded(&dir, &[("r1", "fail content"), ("r2", "beta content")]);
    // Warm r2, then purge it.
    {
        let warm = Arc::new(CountingEmbedder::default());
        let warm_dyn: Arc<dyn Embedder> = warm.clone();
        let source = PersistentEmbeddingSource::open(Arc::clone(&store), warm_dyn);
        source.vectors(&[mem_id("r2")]).expect("warm r2");
    }
    store
        .delete(
            &mem_id("r2"),
            Timestamp::from_millis(CREATED_MS + 5_000).expect("valid ts"),
        )
        .expect("purge r2");
    let failer: Arc<dyn Embedder> = Arc::new(FailOnceEmbedder::default());
    let source = PersistentEmbeddingSource::open(Arc::clone(&store), Arc::clone(&failer));
    let result = source.vectors(&[mem_id("r1"), mem_id("r2")]);
    assert!(
        matches!(result, Err(RetrievalError::EmbedderFailed(_))),
        "the injected embed failure is the typed error: {result:?}"
    );
    // Mechanism pin FIRST: the journaled Remove(r2) survived the early
    // return, and the failed batch persisted no entry for r1.
    let bytes = std::fs::read(journal_path(&dir)).expect("journal exists");
    let replay = replay_journal(&bytes).expect("journal replays");
    assert!(
        replay.cache.get(&mem_id("r2")).is_none(),
        "the r2 removal frame survived the embed-failure early return"
    );
    assert!(
        replay.cache.get(&mem_id("r1")).is_none(),
        "the failed batch persisted no entry for r1"
    );
    // REOPEN path: the purged r2 is not served and not re-embedded.
    let verifier = Arc::new(CountingEmbedder::default());
    let verifier_dyn: Arc<dyn Embedder> = verifier.clone();
    let reopened = PersistentEmbeddingSource::open(Arc::clone(&store), verifier_dyn);
    let entries = reopened
        .vectors(&[mem_id("r1"), mem_id("r2")])
        .expect("the reopened search answers");
    assert_eq!(
        entries.len(),
        1,
        "only r1 answers; the purged r2 is never served"
    );
    assert_eq!(
        verifier.calls(),
        1,
        "only r1 is embedded; the purged r2 is never re-embedded"
    );
}

// --- A1: a mid-batch invalid vector persists the entries inserted before it;
// --- the reopened source serves them with zero re-embeds, and the invalid
// --- entry is not persisted.

#[test]
fn vp_a1_mid_batch_invalid_vector_persists_earlier_entries() {
    let dir = tempfile::tempdir().expect("temp dir");
    let (_state, store, _clock) = seeded(
        &dir,
        &[
            ("r1", "alpha content"),
            ("r2", "beta content"),
            ("r3", "nan content"),
        ],
    );
    let nan: Arc<dyn Embedder> = Arc::new(NanEmbedder);
    let source = PersistentEmbeddingSource::open(Arc::clone(&store), Arc::clone(&nan));
    let result = source.vectors(&[mem_id("r1"), mem_id("r2"), mem_id("r3")]);
    match &result {
        Err(RetrievalError::VectorFailed(message)) => assert_eq!(
            message, "the provider returned an invalid embedding vector",
            "the exact typed error text"
        ),
        other => panic!("expected the typed VectorFailed error, got {other:?}"),
    }
    // REOPEN: the entries inserted before the failure are persisted.
    let verifier = Arc::new(CountingEmbedder::default());
    let verifier_dyn: Arc<dyn Embedder> = verifier.clone();
    let reopened = PersistentEmbeddingSource::open(Arc::clone(&store), verifier_dyn);
    let entries = reopened
        .vectors(&[mem_id("r1"), mem_id("r2")])
        .expect("the reopened search answers");
    assert_eq!(entries.len(), 2, "both earlier entries are served");
    assert_eq!(
        verifier.calls(),
        0,
        "zero re-embeds: the earlier entries were persisted before the failure"
    );
    // The invalid entry was never persisted.
    let bytes = std::fs::read(journal_path(&dir)).expect("journal exists");
    let replay = replay_journal(&bytes).expect("journal replays");
    assert!(
        replay.cache.get(&mem_id("r3")).is_none(),
        "the invalid entry was not persisted"
    );
    assert!(replay.cache.get(&mem_id("r1")).is_some());
    assert!(replay.cache.get(&mem_id("r2")).is_some());
}
