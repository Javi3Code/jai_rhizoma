//! Follow-up hardening tests for the persistent embedding sidecar (L6
//! follow-ups F1-F3 and verifier advisories A1-A2 from
//! `odd/tasks/vector-storage-pgvector.md`). Each test pins one finding
//! through the public interface:
//!
//! * F1/A4: a failed atomic write reclaims its temp file best-effort, so a
//!   sustained persistence failure never grows the store directory without
//!   bound;
//! * F2: the once-per-burst persistence-failure warning is emitted outside
//!   the state mutex, so a slow tracing subscriber never serializes the
//!   search path;
//! * F3/A2: journaled `CacheOp::Remove` frames survive the single-flight
//!   re-check path (every miss resolved by a concurrent thread) and the
//!   embed-failure / cardinality-mismatch early returns;
//! * A1: a mid-batch invalid vector persists the entries inserted before the
//!   failure instead of leaving them journal-only in memory.

use std::sync::Arc;
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::mpsc;
use std::time::{Duration, Instant};

use rhizoma_domain::{
    AgentId, Clock, EpisodicBody, KindBody, MemoryId, MemoryKind, MemoryRecord, Scope, SourceRef,
    Timestamp,
};
use rhizoma_observability::{InMemorySink, ObservabilityConfig, ObserverHandle};
use rhizoma_retrieval::{EmbedRole, Embedder, RetrievalResult, VectorSource};
use rhizoma_server::providers::PersistentEmbeddingSource;
use rhizoma_server::{AppParts, AppState, RetrievalProviders};
use rhizoma_storage::{Store, StoreConfig};
use rhizoma_vector::replay_journal;
use tempfile::TempDir;

const AGENT: &str = "local";
const CREATED_MS: i64 = 1_600_000_000_000;
/// The cache identity every test embedder reports. The test doubles below
/// stand in for ONE logical embedding function (their failure modes are test
/// mechanics, not identity changes), and `PersistentEmbeddingSource::open`
/// keys the sidecar identity on `embedder.name()` — a shared name keeps the
/// identity stable across the warm/active/verifier sources so entries are
/// never pruned as foreign (the V1 identity-invalidation feature) before the
/// durability check runs.
const EMBEDDER_IDENTITY: &str = "test-embedder";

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

/// A store seeded with the given records.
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

/// A deterministic counting embedder: every text embeds to a 4-component
/// vector derived from its first bytes, and every call is counted.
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

/// An embedder that fails the first batch containing a "fail" text and
/// succeeds afterwards: the observable seam for the embed-failure early
/// return (F3/A2).
#[derive(Default)]
struct FailOnceEmbedder {
    failed: AtomicUsize,
}

impl Embedder for FailOnceEmbedder {
    fn embed(&self, texts: &[String], _role: EmbedRole) -> RetrievalResult<Vec<Vec<f32>>> {
        if texts.iter().any(|text| text.contains("fail"))
            && self.failed.fetch_add(1, Ordering::SeqCst) == 0
        {
            return Err(rhizoma_retrieval::RetrievalError::EmbedderFailed(
                "injected embed failure".to_string(),
            ));
        }
        Ok(texts.iter().map(|text| vector_for(text)).collect())
    }

    fn name(&self) -> String {
        EMBEDDER_IDENTITY.to_string()
    }
}

/// An embedder that returns a non-finite (invalid) vector for the text
/// containing "nan": the observable seam for the mid-batch
/// `CacheEntry::new` failure (A1). Earlier texts in the same batch embed to
/// valid vectors, so the batch is partially inserted before the failure.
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

/// A tracing subscriber that blocks inside `event` while a WARN is being
/// emitted: the observable seam for "the warning must not be emitted under
/// the state lock" (F2). It signals on entry and waits to be released.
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

/// A no-op subscriber: installed as an outer scoped dispatcher so the
/// callsite interest is rebuilt from the registered dispatchers
/// (`Rebuilder::Read`) instead of caching a thread-local `Interest::never`
/// (the same pattern the sidecar_hardening burst test uses).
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

/// Collects the sidecar temp-file names left in the store directory.
fn temp_leftovers(dir: &TempDir) -> Vec<String> {
    std::fs::read_dir(dir.path())
        .expect("read dir")
        .filter_map(|entry| entry.ok())
        .map(|entry| entry.file_name().to_string_lossy().into_owned())
        .filter(|name| name.starts_with("store.sqlite3.embeddings.rzjc.tmp"))
        .collect()
}

// --- F1/A4: a failed atomic write reclaims its temp file ----------------------

#[test]
fn failed_persists_reclaim_their_temp_files() {
    let dir = tempfile::tempdir().expect("temp dir");
    let (_state, store, _clock) = seeded(&dir, &[("r1", "alpha content"), ("r2", "beta content")]);
    // Make the journal path unwritable: a directory cannot be the rename
    // target of the atomic write, so every journal persist fails.
    std::fs::create_dir(journal_path(&dir)).expect("journal path as directory");
    let counting = Arc::new(CountingEmbedder::default());
    let counting_dyn: Arc<dyn Embedder> = counting.clone();
    let source = PersistentEmbeddingSource::open(Arc::clone(&store), counting_dyn);

    // Repeated failed persists: each one attempts an atomic write that fails.
    for index in 0..5 {
        let id = if index % 2 == 0 { "r1" } else { "r2" };
        source
            .vectors(&[mem_id(id)])
            .expect("a persistence failure never fails the search");
    }

    let leftovers = temp_leftovers(&dir);
    assert!(
        leftovers.is_empty(),
        "a failed atomic write reclaims its temp file best-effort, so repeated \
         failures never accumulate leftovers: {leftovers:?}"
    );
    // The sidecar still degrades to recompute (the search path is unaffected).
    assert!(counting.calls() >= 1, "the miss path still embeds");
}

// --- F2: the once-per-burst warning is emitted outside the state lock ---------

#[test]
fn persistence_warning_is_emitted_outside_the_state_lock() {
    let dir = tempfile::tempdir().expect("temp dir");
    let (_state, store, _clock) = seeded(&dir, &[("r1", "alpha content")]);
    // Unwritable journal path: the persist fails and the once-per-burst warn
    // fires (R4-silent).
    std::fs::create_dir(journal_path(&dir)).expect("journal path as directory");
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
    let warn_handle = std::thread::spawn(move || {
        // Two nested scoped subscribers (the sidecar_hardening pattern): the
        // outer forces the callsite interest to be rebuilt from the registered
        // dispatchers, the inner is the thread default that receives the WARN.
        tracing::subscriber::with_default(NoopSubscriber, || {
            tracing::subscriber::with_default(blocking, || {
                let _ = source_for_warn.vectors(&[mem_id("r1")]);
            });
        });
    });

    // Wait until the warning subscriber is inside `event`: the warning is
    // being emitted right now.
    entered_rx
        .recv_timeout(Duration::from_secs(5))
        .expect("the persistence warning is emitted");

    // While the warning is being emitted, the state lock must be free: a
    // concurrent stats() read (which takes the state lock) must not be
    // serialized behind the blocked subscriber (F2).
    let (done_tx, done_rx) = mpsc::channel();
    let source_for_stats = Arc::clone(&source);
    std::thread::spawn(move || {
        let _ = source_for_stats.stats();
        let _ = done_tx.send(());
    });
    let served = done_rx.recv_timeout(Duration::from_secs(2));
    assert!(
        served.is_ok(),
        "the state lock is not held across the warning emission: a concurrent \
         stats() read is served while the warning subscriber is blocked"
    );

    release_tx.send(()).expect("release the warn subscriber");
    warn_handle.join().expect("the warn thread completes");
}

// --- F3/A2: removals are durable on the single-flight and error paths ---------

#[test]
fn removals_survive_the_single_flight_resolves_all_misses_path() {
    let dir = tempfile::tempdir().expect("temp dir");
    let (_state, store, _clock) = seeded(&dir, &[("r1", "alpha content"), ("r2", "beta content")]);

    // Warm r2 so it is cached, then purge it: r2 becomes a stale id whose
    // removal must be journaled and persisted.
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

    // The hog thread fills r1 through the SHARED source and holds the
    // single-flight gate across its (blocked) embed, so the main thread's
    // re-check finds r1 resolved and takes the early return (F3).
    let (hog_started_tx, hog_started_rx) = mpsc::channel();
    let (hog_release_tx, hog_release_rx) = mpsc::channel();
    struct HogEmbedder {
        started_tx: mpsc::Sender<()>,
        release_rx: Mutex<mpsc::Receiver<()>>,
    }
    impl Embedder for HogEmbedder {
        fn embed(&self, texts: &[String], _role: EmbedRole) -> RetrievalResult<Vec<Vec<f32>>> {
            if texts.iter().any(|text| text.contains("alpha")) {
                let _ = self.started_tx.send(());
                let _ = self.release_rx.lock().expect("release receiver").recv();
            }
            Ok(texts.iter().map(|text| vector_for(text)).collect())
        }
        fn name(&self) -> String {
            EMBEDDER_IDENTITY.to_string()
        }
    }
    let hog: Arc<dyn Embedder> = Arc::new(HogEmbedder {
        started_tx: hog_started_tx,
        release_rx: Mutex::new(hog_release_rx),
    });
    // One shared source: the hog thread and the main thread are two callers
    // of the same sidecar state, so the hog's merge is visible to the main
    // thread's single-flight re-check.
    let shared = Arc::new(PersistentEmbeddingSource::open(
        Arc::clone(&store),
        Arc::clone(&hog),
    ));
    let hog_handle = std::thread::spawn({
        let shared = Arc::clone(&shared);
        move || shared.vectors(&[mem_id("r1")])
    });
    hog_started_rx
        .recv_timeout(Duration::from_secs(5))
        .expect("the hog embed starts");

    // The main search runs on its own thread: it requests r1 (a miss) and r2
    // (stale) through the same source, journals the r2 removal, then blocks
    // on the gate behind the hog. The release must be sent while the main
    // thread is blocked, so it cannot live on the same thread as the call.
    let shared_for_main = Arc::clone(&shared);
    let main_handle =
        std::thread::spawn(move || shared_for_main.vectors(&[mem_id("r1"), mem_id("r2")]));
    // Give the main thread time to journal the removal and block on the gate
    // (the state-lock work is microseconds; the hog holds the gate, so the
    // main thread parks in `embed_misses`).
    std::thread::sleep(Duration::from_millis(100));

    // Let the hog finish: it merges r1 and releases the gate; the main
    // thread's re-check then resolves r1 and returns early.
    hog_release_tx.send(()).expect("release the hog");
    hog_handle
        .join()
        .expect("the hog search completes")
        .expect("the hog search answers");
    let entries = main_handle
        .join()
        .expect("the main search completes")
        .expect("the main search answers");
    // The purged r2 is stale: it contributes no vector (the frozen contract),
    // so only r1 answers — resolved through the single-flight re-check.
    assert_eq!(
        entries.len(),
        1,
        "only r1 answers; the purged r2 is stale and contributes no vector"
    );

    // The r2 removal must be durable: a fresh source must not serve r2.
    let verifier = Arc::new(CountingEmbedder::default());
    let verifier_dyn: Arc<dyn Embedder> = verifier.clone();
    let reopened = PersistentEmbeddingSource::open(Arc::clone(&store), verifier_dyn);
    let _ = reopened.vectors(&[mem_id("r1"), mem_id("r2")]);
    let stats = reopened.stats();
    assert_eq!(
        stats.hits, 1,
        "only r1 is served from the sidecar; the r2 removal survived the \
         single-flight early return (hits={})",
        stats.hits
    );
}

#[test]
fn removals_survive_an_embed_failure_early_return() {
    let dir = tempfile::tempdir().expect("temp dir");
    let (_state, store, _clock) = seeded(&dir, &[("r1", "fail content"), ("r2", "beta content")]);

    // Warm r2 (the "beta content" record) so it is cached, then purge it.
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

    // A batch whose live record embeds to a "fail" text: the embed fails, so
    // the early return must still persist the journaled r2 removal (F3/A2).
    let failer: Arc<dyn Embedder> = Arc::new(FailOnceEmbedder::default());
    let source = PersistentEmbeddingSource::open(Arc::clone(&store), Arc::clone(&failer));
    let result = source.vectors(&[mem_id("r1"), mem_id("r2")]);
    assert!(
        result.is_err(),
        "the injected embed failure refuses the search as a typed error"
    );

    // The r2 removal must be durable despite the failed search: the journal
    // on disk no longer carries r2's entry. (A purged record can never be
    // served, so the sidecar-level pin is the replayed journal, the same
    // shape the sidecar_hardening churn probes use.)
    let journal_bytes = std::fs::read(journal_path(&dir)).expect("journal exists");
    let replay = replay_journal(&journal_bytes).expect("journal replays");
    assert!(
        replay.cache.get(&mem_id("r2")).is_none(),
        "the r2 removal survived the embed-failure early return"
    );
    assert!(
        replay.cache.get(&mem_id("r1")).is_none(),
        "the failed batch persisted no entry for r1"
    );
}

// --- A1: a mid-batch invalid vector persists the earlier entries --------------

#[test]
fn mid_batch_invalid_vector_persists_the_earlier_entries() {
    let dir = tempfile::tempdir().expect("temp dir");
    // "alpha content" embeds to a valid vector; "nan content" embeds to NaN.
    let (_state, store, _clock) = seeded(&dir, &[("r1", "alpha content"), ("r2", "nan content")]);
    let nan: Arc<dyn Embedder> = Arc::new(NanEmbedder);
    let source = PersistentEmbeddingSource::open(Arc::clone(&store), Arc::clone(&nan));

    // r1 is merged first (valid), then r2 fails `CacheEntry::new` (NaN). The
    // chosen semantics: the entries inserted before the failure are persisted
    // best-effort instead of being left journal-only in memory.
    let result = source.vectors(&[mem_id("r1"), mem_id("r2")]);
    assert!(
        result.is_err(),
        "the invalid vector still refuses the search as a typed error"
    );

    // The r1 insertion (merged before the r2 failure) must be durable.
    let verifier = Arc::new(CountingEmbedder::default());
    let verifier_dyn: Arc<dyn Embedder> = verifier.clone();
    let reopened = PersistentEmbeddingSource::open(Arc::clone(&store), verifier_dyn);
    let entries = reopened
        .vectors(&[mem_id("r1")])
        .expect("the warm path after the partial batch");
    assert_eq!(entries.len(), 1);
    assert_eq!(
        verifier.calls(),
        0,
        "the entry inserted before the mid-batch failure was persisted, so the \
         reopened source serves it without re-embedding"
    );
}

// --- big-o-o1-wave T2: incremental fingerprint cache -------------------------
//
// The sidecar cache tag used to re-hash the full record content (FNV-1a over
// every content byte) for every row on every search. The fingerprint cache
// serves the tag in O(1) per row while the record version is unchanged and
// recomputes only when the record changed. These pins prove the invalidation
// fires on every mutation path the per-row loops see — put, remove and reopen
// — that the cached tag always equals the fresh `cache_tag` computation, and
// that a repeated identical search does not recompute.

/// A record with an explicit record time: the store's per-id version axis is
/// `bi_temporal.record_time` (set from `created_at` by `MemoryRecord::new`),
/// and an edit must carry a strictly later record time than the current
/// version (the store refuses duplicates and regressions with `Conflict`).
fn record_at(id: &str, content: &str, ms: i64) -> MemoryRecord {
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
        Timestamp::from_millis(ms).expect("valid timestamp"),
    )
    .expect("valid record")
}

/// The test-side replica of the production cache tag: FNV-1a 64 over the
/// content bytes in the `{identity}|fp:{hex}|len:{len}` format. The pins
/// compare the sidecar entry's provider tag against this fresh computation
/// after every mutation path, so a stale or mis-formatted cached tag fails
/// the pin (S2: the tag format stays byte-identical).
fn expected_tag(content: &str) -> String {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for byte in content.as_bytes() {
        hash ^= u64::from(*byte);
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    format!("{EMBEDDER_IDENTITY}|fp:{hash:016x}|len:{}", content.len())
}

/// The provider tag of the sidecar entry for `id` in the persisted journal,
/// or `None` when the entry is absent (removed or never written).
fn journal_tag(dir: &TempDir, id: &str) -> Option<String> {
    let journal_bytes = std::fs::read(journal_path(dir)).expect("journal exists");
    let replay = replay_journal(&journal_bytes).expect("journal replays");
    replay
        .cache
        .get(&mem_id(id))
        .map(|entry| entry.provider.clone())
}

// --- T2 (agent-memory-hot-paths, S1): within-batch dedup of exact document
// --- texts in one `PersistentEmbeddingSource::embed_misses` pending batch.
// --- The provider embeds each unique text once per batch, in first-seen
// --- order; every row keeps its own cache entry, journal frame, per-ID tag
// --- and vector mapping, and the failure semantics are unchanged.

/// A fake embedder that records the actual texts it embeds (not just the
/// call count): the observable seam for "the provider embeds each unique
/// text once per pending batch, in first-seen order".
#[derive(Default)]
struct RecordingEmbedder {
    calls: AtomicUsize,
    embedded: Mutex<Vec<String>>,
}

impl RecordingEmbedder {
    fn calls(&self) -> usize {
        self.calls.load(Ordering::SeqCst)
    }

    fn embedded_texts(&self) -> Vec<String> {
        self.embedded.lock().expect("record lock").clone()
    }
}

impl Embedder for RecordingEmbedder {
    fn embed(&self, texts: &[String], _role: EmbedRole) -> RetrievalResult<Vec<Vec<f32>>> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        self.embedded
            .lock()
            .expect("record lock")
            .extend(texts.iter().cloned());
        Ok(texts.iter().map(|text| vector_for(text)).collect())
    }

    fn name(&self) -> String {
        EMBEDDER_IDENTITY.to_string()
    }
}

/// An embedder that returns one vector too few for the texts it receives:
/// the cardinality-mismatch seam for the deduplicated batch.
struct ShortEmbedder;

impl Embedder for ShortEmbedder {
    fn embed(&self, texts: &[String], _role: EmbedRole) -> RetrievalResult<Vec<Vec<f32>>> {
        let mut vectors: Vec<Vec<f32>> = texts.iter().map(|text| vector_for(text)).collect();
        vectors.pop();
        Ok(vectors)
    }

    fn name(&self) -> String {
        EMBEDDER_IDENTITY.to_string()
    }
}

/// The canonical store file bytes: the "no unintended mutations" pin for a
/// failed batch (the sidecar never touches the store).
fn store_bytes(dir: &TempDir) -> Vec<u8> {
    std::fs::read(dir.path().join("store.sqlite3")).expect("store file exists")
}

#[test]
fn duplicate_texts_embed_once_per_batch_with_first_seen_order_and_per_id_alignment() {
    let dir = tempfile::tempdir().expect("temp dir");
    // Non-adjacent exact duplicates: r3 repeats r1's text, r2 is distinct.
    let (_state, store, _clock) = seeded(
        &dir,
        &[
            ("r1", "alpha content"),
            ("r2", "beta content"),
            ("r3", "alpha content"),
        ],
    );
    let recorder = Arc::new(RecordingEmbedder::default());
    let recorder_dyn: Arc<dyn Embedder> = recorder.clone();
    let source = PersistentEmbeddingSource::open(Arc::clone(&store), recorder_dyn);
    let ids = [mem_id("r1"), mem_id("r2"), mem_id("r3")];

    // COLD: the pending batch carries three rows but two unique texts; the
    // provider embeds each unique text once, in first-seen order.
    let first = source.vectors(&ids).expect("the cold path answers");
    assert_eq!(first.len(), 3, "one vector per requested row");
    assert_eq!(
        recorder.embedded_texts(),
        vec!["alpha content".to_string(), "beta content".to_string()],
        "the provider embeds each unique text once, in first-seen order"
    );
    assert_eq!(
        first[0].vector,
        vector_for("alpha content"),
        "r1 keeps its own vector"
    );
    assert_eq!(
        first[1].vector,
        vector_for("beta content"),
        "r2 keeps its own vector"
    );
    assert_eq!(
        first[2].vector,
        vector_for("alpha content"),
        "the duplicate row maps to the same vector as its first occurrence"
    );

    // WARM: the repeated identical request performs zero embedding
    // computations and serves the same vectors.
    let second = source.vectors(&ids).expect("the warm path answers");
    assert_eq!(second, first, "the warm path serves the cached vectors");
    assert_eq!(recorder.calls(), 1, "the warm request embeds nothing");
    assert_eq!(
        recorder.embedded_texts().len(),
        2,
        "the warm request embeds no additional texts"
    );

    // REOPENED JOURNAL: every row owns its own cache entry, so a fresh
    // source serves all three rows from the sidecar with zero embeds.
    drop(source);
    let reopened_recorder = Arc::new(RecordingEmbedder::default());
    let reopened_dyn: Arc<dyn Embedder> = reopened_recorder.clone();
    let reopened = PersistentEmbeddingSource::open(Arc::clone(&store), reopened_dyn);
    let third = reopened.vectors(&ids).expect("the reopened path answers");
    assert_eq!(
        third, first,
        "the reopened source serves the persisted vectors"
    );
    assert_eq!(
        reopened_recorder.calls(),
        0,
        "the reopened source embeds nothing: per-ID entries are durable"
    );
}

#[test]
fn a_cardinality_mismatch_on_a_deduplicated_batch_mutates_nothing() {
    let dir = tempfile::tempdir().expect("temp dir");
    let (_state, store, _clock) = seeded(
        &dir,
        &[
            ("r1", "alpha content"),
            ("r2", "alpha content"),
            ("r3", "beta content"),
        ],
    );
    let before = store_bytes(&dir);
    let short: Arc<dyn Embedder> = Arc::new(ShortEmbedder);
    let source = PersistentEmbeddingSource::open(Arc::clone(&store), short);
    let error = source
        .vectors(&[mem_id("r1"), mem_id("r2"), mem_id("r3")])
        .expect_err("the mismatch refuses the deduplicated batch as a typed error");
    match &error {
        rhizoma_retrieval::RetrievalError::EmbedderFailed(message) => assert!(
            message.contains("cardinality"),
            "the refusal names the cardinality mismatch: {message}"
        ),
        other => panic!("the refusal is the typed embed failure, got {other}"),
    }
    assert_eq!(
        store_bytes(&dir),
        before,
        "a failed deduplicated batch never touches the store"
    );
    // No cache pollution: a fresh source re-embeds every row.
    let good = Arc::new(RecordingEmbedder::default());
    let good_dyn: Arc<dyn Embedder> = good.clone();
    let source2 = PersistentEmbeddingSource::open(Arc::clone(&store), good_dyn);
    let entries = source2
        .vectors(&[mem_id("r1"), mem_id("r2"), mem_id("r3")])
        .expect("the recompute answers");
    assert_eq!(entries.len(), 3);
    assert_eq!(
        good.embedded_texts(),
        vec!["alpha content".to_string(), "beta content".to_string()],
        "the failed batch persisted no entry: the recompute dedups again"
    );
}

#[test]
fn a_mid_batch_invalid_vector_after_a_duplicate_keeps_the_failure_semantics() {
    let dir = tempfile::tempdir().expect("temp dir");
    // r3 repeats r1's text; r2's text embeds to NaN. The merge order is the
    // pending order: r1 (valid) merges, r2 fails `CacheEntry::new`, the loop
    // breaks before r3 — the A1 semantics unchanged by the dedup.
    let (_state, store, _clock) = seeded(
        &dir,
        &[
            ("r1", "alpha content"),
            ("r2", "nan content"),
            ("r3", "alpha content"),
        ],
    );
    let nan: Arc<dyn Embedder> = Arc::new(NanEmbedder);
    let source = PersistentEmbeddingSource::open(Arc::clone(&store), Arc::clone(&nan));
    let result = source.vectors(&[mem_id("r1"), mem_id("r2"), mem_id("r3")]);
    assert!(
        result.is_err(),
        "the invalid vector still refuses the search as a typed error"
    );
    drop(source);

    // The r1 insertion (merged before the r2 failure) is durable; r2 and the
    // duplicate r3 are not. A reopened source serves r1 without re-embedding
    // and re-embeds only r3's text.
    let verifier = Arc::new(RecordingEmbedder::default());
    let verifier_dyn: Arc<dyn Embedder> = verifier.clone();
    let reopened = PersistentEmbeddingSource::open(Arc::clone(&store), verifier_dyn);
    let entries = reopened
        .vectors(&[mem_id("r1"), mem_id("r3")])
        .expect("the partial-batch follow-up answers");
    assert_eq!(entries.len(), 2);
    assert_eq!(
        verifier.embedded_texts(),
        vec!["alpha content".to_string()],
        "only the unmerged duplicate row re-embeds; r1 was persisted before \
         the mid-batch failure"
    );
    assert_eq!(entries[0].vector, vector_for("alpha content"));
    assert_eq!(entries[1].vector, vector_for("alpha content"));
}

#[test]
fn fingerprint_cache_invalidates_on_put_remove_and_reopen() {
    let dir = tempfile::tempdir().expect("temp dir");
    let (_state, store, _clock) = seeded(&dir, &[("r1", "alpha content"), ("r2", "beta content")]);
    let counting = Arc::new(CountingEmbedder::default());
    let counting_dyn: Arc<dyn Embedder> = counting.clone();
    let source = PersistentEmbeddingSource::open(Arc::clone(&store), counting_dyn);

    // Cold search: both rows hash their content once (the fingerprint cache
    // is cold) and embed once. The cached tag equals the fresh computation.
    source
        .vectors(&[mem_id("r1"), mem_id("r2")])
        .expect("cold search");
    assert_eq!(
        source.fingerprint_recompute_count(),
        2,
        "the cold search hashes each record content once"
    );
    assert_eq!(counting.calls(), 1, "the cold search embeds one batch");
    assert_eq!(
        journal_tag(&dir, "r1").as_deref(),
        Some(expected_tag("alpha content").as_str()),
        "the cached tag equals the fresh cache_tag computation"
    );
    assert_eq!(
        journal_tag(&dir, "r2").as_deref(),
        Some(expected_tag("beta content").as_str()),
        "the cached tag equals the fresh cache_tag computation"
    );

    // A repeated identical search: the fingerprint cache serves both tags in
    // O(1) per row — no content re-hash, no re-embed.
    source
        .vectors(&[mem_id("r1"), mem_id("r2")])
        .expect("warm search");
    assert_eq!(
        source.fingerprint_recompute_count(),
        2,
        "a repeated identical search does not recompute fingerprints"
    );
    assert_eq!(
        counting.calls(),
        1,
        "a repeated identical search does not re-embed"
    );

    // PUT an existing id: the record version changed, so only that record's
    // fingerprint is recomputed (per-record invalidation) and only that
    // record re-embeds; the cached tag equals the fresh computation of the
    // new content and the untouched record keeps its tag.
    store
        .put(&record_at("r1", "alpha v2", CREATED_MS + 10_000))
        .expect("edit r1");
    source
        .vectors(&[mem_id("r1"), mem_id("r2")])
        .expect("search after put");
    assert_eq!(
        source.fingerprint_recompute_count(),
        3,
        "only the edited record's fingerprint is recomputed"
    );
    assert_eq!(counting.calls(), 2, "only the edited record re-embeds");
    assert_eq!(
        journal_tag(&dir, "r1").as_deref(),
        Some(expected_tag("alpha v2").as_str()),
        "the cached tag equals the fresh computation after the put"
    );
    assert_eq!(
        journal_tag(&dir, "r2").as_deref(),
        Some(expected_tag("beta content").as_str()),
        "the untouched record keeps its tag"
    );

    // REMOVE: the purged record contributes no vector and its sidecar entry
    // is dropped; no fingerprint is recomputed for it.
    store
        .delete(
            &mem_id("r2"),
            Timestamp::from_millis(CREATED_MS + 20_000).expect("valid ts"),
        )
        .expect("purge r2");
    let entries = source
        .vectors(&[mem_id("r1"), mem_id("r2")])
        .expect("search after remove");
    assert_eq!(entries.len(), 1, "the purged record contributes no vector");
    assert_eq!(
        source.fingerprint_recompute_count(),
        3,
        "the removed record recomputes no fingerprint"
    );
    assert!(
        journal_tag(&dir, "r2").is_none(),
        "the removed record's sidecar entry is gone"
    );

    // A purged-and-reused id: the re-put carries a strictly later record
    // time, so the fingerprint cache cannot serve the removed record's stale
    // entry — it recomputes and re-embeds.
    store
        .put(&record_at("r2", "gamma content", CREATED_MS + 30_000))
        .expect("re-put r2");
    source
        .vectors(&[mem_id("r2")])
        .expect("search after re-put");
    assert_eq!(
        source.fingerprint_recompute_count(),
        4,
        "the reused id recomputes its fingerprint"
    );
    assert_eq!(counting.calls(), 3, "the reused id re-embeds");
    assert_eq!(
        journal_tag(&dir, "r2").as_deref(),
        Some(expected_tag("gamma content").as_str()),
        "the reused id's cached tag equals the fresh computation"
    );

    // REOPEN: a fresh source has a cold fingerprint cache — every requested
    // row re-hashes once — but the sidecar still serves the persisted vectors:
    // the reopened source's fresh tag computation matches the persisted entry
    // (a hit, zero embeds).
    drop(source);
    let verifier = Arc::new(CountingEmbedder::default());
    let verifier_dyn: Arc<dyn Embedder> = verifier.clone();
    let reopened = PersistentEmbeddingSource::open(Arc::clone(&store), verifier_dyn);
    let entries = reopened.vectors(&[mem_id("r1")]).expect("reopened search");
    assert_eq!(entries.len(), 1);
    assert_eq!(
        reopened.fingerprint_recompute_count(),
        1,
        "the reopened source recomputes every requested fingerprint once"
    );
    assert_eq!(
        verifier.calls(),
        0,
        "the reopened source serves the persisted vector: its fresh tag \
         computation matches the persisted entry"
    );
    assert_eq!(reopened.stats().hits, 1);
}

// --- T2 measurement harness (own-scenario numbers, run explicitly) ------------

/// Paired synthetic measurement for the within-batch dedup (T2): a
/// duplicate-heavy corpus (every record repeats one of `unique` texts) run
/// cold (every row a miss) against warm (every row a cache hit) through the
/// deterministic fake. Prints the fixture shape and a digest of the record
/// list so the run is reproducible; own-scenario numbers, never a quality
/// claim. Run with `--ignored --nocapture`.
#[test]
#[ignore = "measurement harness: run with --ignored --nocapture; prints fake-provider cold vs warm dedup numbers"]
fn measure_duplicate_batch_dedup_latency_fake_provider() {
    let dir = tempfile::tempdir().expect("temp dir");
    // Fixture: 120 records over 30 unique texts (4x duplication), digest of
    // the record list printed for reproducibility.
    let unique: Vec<String> = (0..30)
        .map(|index| format!("duplicate batch fixture text {index:03} about memory hot paths"))
        .collect();
    let records: Vec<(String, String)> = (0..120)
        .map(|index| (format!("d{index:03}"), unique[index % 30].clone()))
        .collect();
    let mut digest: u64 = 0xcbf2_9ce4_8422_2325;
    for (id, content) in &records {
        for byte in id.as_bytes().iter().chain(content.as_bytes()) {
            digest ^= u64::from(*byte);
            digest = digest.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
    let (_state, store, _clock) = seeded(
        &dir,
        &records
            .iter()
            .map(|(id, content)| (id.as_str(), content.as_str()))
            .collect::<Vec<_>>(),
    );
    let recorder = Arc::new(RecordingEmbedder::default());
    let recorder_dyn: Arc<dyn Embedder> = recorder.clone();
    let source = PersistentEmbeddingSource::open(Arc::clone(&store), recorder_dyn);
    let ids: Vec<MemoryId> = records.iter().map(|(id, _)| mem_id(id)).collect();

    let cold_start = Instant::now();
    let cold = source.vectors(&ids).expect("the cold path answers");
    let cold_ms = cold_start.elapsed().as_secs_f64() * 1000.0;
    let cold_texts = recorder.embedded_texts().len();

    let mut warm_ms = [0.0f64; 5];
    for sample in &mut warm_ms {
        let start = Instant::now();
        let warm = source.vectors(&ids).expect("the warm path answers");
        *sample = start.elapsed().as_secs_f64() * 1000.0;
        assert_eq!(warm, cold);
    }
    let warm_avg = warm_ms.iter().sum::<f64>() / warm_ms.len() as f64;
    println!(
        "dedup measurement (own scenario, 120 records / 30 unique texts, fixture \
         digest {digest:016x}, deterministic fake embedder): cold={cold_ms:.3}ms \
         warm_avg={warm_avg:.3}ms embedded_texts_cold={cold_texts} (rows=120, \
         unique=30) embed_calls={}",
        recorder.calls(),
    );
    assert_eq!(
        cold_texts, 30,
        "the cold batch embeds each unique text once"
    );
    assert_eq!(recorder.calls(), 1, "the warm requests embed nothing");
}
