//! Hardening tests for the persistent embedding sidecar (L5 follow-ups from
//! the native review and the independent verifier). Each test pins one
//! advisory through the public interface:
//!
//! * a warm cache hit is never serialized behind a concurrent slow embed
//!   (R1-001/R3-lock/R4-lock), and concurrent identical misses single-flight
//!   to one embed batch instead of stampeding duplicate embeds;
//! * journal-only frames loaded on reopen survive a later persist below the
//!   compaction threshold (R4-journal-reload-overwrite).

use std::sync::Arc;
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::mpsc;
use std::time::Duration;

use rhizoma_domain::{
    AgentId, Clock, EpisodicBody, KindBody, MemoryId, MemoryKind, MemoryRecord, Scope, SourceRef,
    Timestamp,
};
use rhizoma_observability::{InMemorySink, ObservabilityConfig, ObserverHandle};
use rhizoma_retrieval::{EmbedRole, Embedder, RetrievalResult, VectorSource};
use rhizoma_server::providers::{CachedQueryEmbedder, PersistentEmbeddingSource};
use rhizoma_server::{AppParts, AppState, RetrievalProviders};
use rhizoma_storage::{Store, StoreConfig};
use rhizoma_vector::replay_journal;
use tempfile::TempDir;

const AGENT: &str = "local";
const CREATED_MS: i64 = 1_600_000_000_000;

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

impl Embedder for CountingEmbedder {
    fn embed(&self, texts: &[String], _role: EmbedRole) -> RetrievalResult<Vec<Vec<f32>>> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        self.texts.fetch_add(texts.len(), Ordering::SeqCst);
        Ok(texts.iter().map(|text| vector_for(text)).collect())
    }

    fn name(&self) -> String {
        "counting-embedder".to_string()
    }
}

/// An embedder that blocks the first batch containing a "slow" text until
/// released: the observable seam for "the lock must not be held across the
/// embed call".
struct SlowEmbedder {
    started_tx: mpsc::Sender<()>,
    // `mpsc::Receiver` is Send but not Sync; the mutex keeps the embedder
    // Sync so it can ride the `Arc<dyn Embedder>` seam.
    release_rx: Mutex<mpsc::Receiver<()>>,
}

impl Embedder for SlowEmbedder {
    fn embed(&self, texts: &[String], _role: EmbedRole) -> RetrievalResult<Vec<Vec<f32>>> {
        if texts.iter().any(|text| text.contains("slow")) {
            let _ = self.started_tx.send(());
            let _ = self.release_rx.lock().expect("release receiver").recv();
        }
        Ok(texts.iter().map(|text| vector_for(text)).collect())
    }

    fn name(&self) -> String {
        "slow-embedder".to_string()
    }
}

/// Extracts the `message` field of a tracing event (the workspace capture
/// pattern; only the message is needed to pin the surfacing).
struct MessageVisitor(Option<String>);

impl tracing::field::Visit for MessageVisitor {
    fn record_debug(&mut self, field: &tracing::field::Field, value: &dyn std::fmt::Debug) {
        if field.name() == "message" {
            self.0 = Some(format!("{value:?}"));
        }
    }

    fn record_str(&mut self, field: &tracing::field::Field, value: &str) {
        if field.name() == "message" {
            self.0 = Some(value.to_string());
        }
    }
}

/// Captures `tracing` WARN events so the once-per-burst persistence-failure
/// surfacing (R4-silent) can be observed through the public interface.
#[derive(Default)]
struct WarnCapture {
    messages: Arc<Mutex<Vec<String>>>,
}

impl WarnCapture {
    fn new() -> (Self, Arc<Mutex<Vec<String>>>) {
        let messages = Arc::new(Mutex::new(Vec::new()));
        (
            Self {
                messages: Arc::clone(&messages),
            },
            messages,
        )
    }
}

impl tracing::Subscriber for WarnCapture {
    fn enabled(&self, _metadata: &tracing::Metadata<'_>) -> bool {
        true
    }

    fn new_span(&self, _attrs: &tracing::span::Attributes<'_>) -> tracing::span::Id {
        tracing::span::Id::from_u64(1)
    }

    fn record(&self, _span: &tracing::span::Id, _values: &tracing::span::Record<'_>) {}

    fn record_follows_from(&self, _span: &tracing::span::Id, _follows: &tracing::span::Id) {}

    fn event(&self, event: &tracing::Event<'_>) {
        if *event.metadata().level() != tracing::Level::WARN {
            return;
        }
        let mut visitor = MessageVisitor(None);
        event.record(&mut visitor);
        self.messages
            .lock()
            .expect("lock")
            .push(visitor.0.unwrap_or_default());
    }

    fn enter(&self, _span: &tracing::span::Id) {}

    fn exit(&self, _span: &tracing::span::Id) {}
}

// --- R1-001/R3-lock/R4-lock: the lock is not held across the embed call -----

#[test]
fn a_warm_cache_hit_is_not_blocked_by_a_concurrent_slow_embed() {
    let dir = tempfile::tempdir().expect("temp dir");
    let (_state, store, _clock) = seeded(
        &dir,
        &[
            ("r1", "fast content about alpha"),
            ("r2", "slow content about beta"),
        ],
    );
    let (started_tx, started_rx) = mpsc::channel();
    let (release_tx, release_rx) = mpsc::channel();
    let embedder: Arc<dyn Embedder> = Arc::new(SlowEmbedder {
        started_tx,
        release_rx: Mutex::new(release_rx),
    });
    let source = Arc::new(PersistentEmbeddingSource::open(
        Arc::clone(&store),
        Arc::clone(&embedder),
    ));

    // Warm r1 so the concurrent call below is a pure cache hit.
    source.vectors(&[mem_id("r1")]).expect("cold r1 answers");

    // A concurrent search over the slow record blocks inside the embed call.
    let slow_source = Arc::clone(&source);
    let slow = std::thread::spawn(move || slow_source.vectors(&[mem_id("r2")]));
    started_rx
        .recv_timeout(Duration::from_secs(5))
        .expect("the slow embed starts");

    // The warm hit must be served without waiting behind the blocked embed.
    let warm_source = Arc::clone(&source);
    let (done_tx, done_rx) = mpsc::channel();
    std::thread::spawn(move || {
        let result = warm_source.vectors(&[mem_id("r1")]);
        let _ = done_tx.send(result.is_ok());
    });
    let served = done_rx.recv_timeout(Duration::from_secs(2));
    assert!(
        served.is_ok_and(|ok| ok),
        "a warm cache hit is served while another embed is in flight"
    );

    release_tx.send(()).expect("release the slow embed");
    let slow_result = slow
        .join()
        .expect("the slow search completes")
        .expect("the slow path answers");
    assert_eq!(slow_result.len(), 1);
}

#[test]
fn concurrent_identical_misses_single_flight_to_one_embed_batch() {
    let dir = tempfile::tempdir().expect("temp dir");
    let (_state, store, _clock) = seeded(&dir, &[("r1", "alpha content"), ("r2", "beta content")]);
    let counting = Arc::new(CountingEmbedder::default());
    let counting_dyn: Arc<dyn Embedder> = counting.clone();
    let source = Arc::new(PersistentEmbeddingSource::open(
        Arc::clone(&store),
        counting_dyn,
    ));
    let ids = [mem_id("r1"), mem_id("r2")];
    let first_ids = ids.clone();
    let first_source = Arc::clone(&source);
    let first = std::thread::spawn(move || first_source.vectors(&first_ids));
    let second_source = Arc::clone(&source);
    let second = std::thread::spawn(move || second_source.vectors(&ids));
    let first_entries = first.join().expect("thread one").expect("one answers");
    let second_entries = second.join().expect("thread two").expect("two answers");
    assert_eq!(first_entries, second_entries);
    assert_eq!(
        counting.calls(),
        1,
        "concurrent identical misses single-flight to one embed batch"
    );
    assert_eq!(counting.texts(), 2);
}

fn journal_path(dir: &TempDir) -> std::path::PathBuf {
    dir.path().join("store.sqlite3.embeddings.rzjc")
}

// --- R4-silent: observable persistence degradation ---------------------------

#[test]
fn sidecar_stats_expose_hits_misses_and_persistence_failures() {
    let dir = tempfile::tempdir().expect("temp dir");
    let (_state, store, _clock) = seeded(&dir, &[("r1", "alpha content"), ("r2", "beta content")]);
    let counting = Arc::new(CountingEmbedder::default());
    let counting_dyn: Arc<dyn Embedder> = counting.clone();
    let source = PersistentEmbeddingSource::open(Arc::clone(&store), counting_dyn);

    let initial = source.stats();
    assert_eq!(initial.hits, 0);
    assert_eq!(initial.misses, 0);
    assert_eq!(initial.persistence_failures, 0);

    source
        .vectors(&[mem_id("r1"), mem_id("r2")])
        .expect("cold path");
    let after_cold = source.stats();
    assert_eq!(after_cold.hits, 0, "a cold batch has no hits");
    assert_eq!(after_cold.misses, 2, "both rows missed");
    assert_eq!(
        after_cold.persistence_failures, 0,
        "a healthy sidecar has no failures"
    );

    source
        .vectors(&[mem_id("r1"), mem_id("r2")])
        .expect("warm path");
    let after_warm = source.stats();
    assert_eq!(
        after_warm.hits, 2,
        "the warm batch served both rows from the sidecar"
    );
    assert_eq!(after_warm.misses, 2, "the miss count is cumulative");
    assert_eq!(after_warm.persistence_failures, 0);
}

#[test]
fn persistence_failures_are_counted_and_never_fail_a_search() {
    let dir = tempfile::tempdir().expect("temp dir");
    let (_state, store, _clock) = seeded(&dir, &[("r1", "alpha content"), ("r2", "beta content")]);
    // Make the journal path unwritable: a directory cannot be the rename
    // target of the atomic write, so every journal persist fails.
    std::fs::create_dir(journal_path(&dir)).expect("journal path as directory");
    let counting = Arc::new(CountingEmbedder::default());
    let counting_dyn: Arc<dyn Embedder> = counting.clone();
    let source = PersistentEmbeddingSource::open(Arc::clone(&store), counting_dyn);
    let entries = source
        .vectors(&[mem_id("r1"), mem_id("r2")])
        .expect("a persistence failure never fails the search");
    assert_eq!(entries.len(), 2);
    assert_eq!(counting.calls(), 1);
    let stats = source.stats();
    assert!(
        stats.persistence_failures >= 1,
        "the failed journal write is observable: {stats:?}"
    );
}

#[test]
fn persistence_failure_surfaces_once_per_burst_not_per_call() {
    let dir = tempfile::tempdir().expect("temp dir");
    let (_state, store, _clock) = seeded(&dir, &[("r1", "alpha content"), ("r2", "beta content")]);
    // Unwritable journal path: every persist fails.
    std::fs::create_dir(journal_path(&dir)).expect("journal path as directory");
    let counting = Arc::new(CountingEmbedder::default());
    let counting_dyn: Arc<dyn Embedder> = counting.clone();
    let source = PersistentEmbeddingSource::open(Arc::clone(&store), counting_dyn);

    // Two nested scoped subscribers are installed on purpose. With a single
    // scoped subscriber, tracing caches this callsite's interest through
    // `Rebuilder::JustOne`, which resolves the *thread-local* default via
    // `get_default`; under a parallel test binary that resolution can land on
    // `NONE` and cache `Interest::never` process-wide, silently dropping the
    // WARN (the flakiness this replaces). A second live dispatcher forces
    // `has_just_one == false`, so the interest is rebuilt from the registered
    // dispatchers (`Rebuilder::Read`) deterministically. The inner subscriber
    // is the thread default that receives the event.
    let (outer, _outer_messages) = WarnCapture::new();
    let (capture, messages) = WarnCapture::new();
    tracing::subscriber::with_default(outer, || {
        tracing::subscriber::with_default(capture, || {
            // First miss batch: the first failure of the burst is surfaced once.
            source
                .vectors(&[mem_id("r1")])
                .expect("search still answers");
            // Second miss batch: a consecutive failure is NOT surfaced again.
            source
                .vectors(&[mem_id("r2")])
                .expect("search still answers");
        });
    });

    let warns = messages.lock().expect("lock");
    assert_eq!(
        warns.len(),
        1,
        "the persistence failure is surfaced at most once per burst, not per call: {warns:?}"
    );
    assert!(
        warns[0].contains("persistence failed"),
        "the surfaced warning names the persistence failure: {}",
        warns[0]
    );
}

// --- verifier V1: the sidecar does not grow monotonically with churn ----------

#[test]
fn a_purged_record_entry_is_removed_from_the_sidecar() {
    let dir = tempfile::tempdir().expect("temp dir");
    let (state, store, _clock) = seeded(&dir, &[("r1", "alpha content"), ("r2", "beta content")]);
    let counting = Arc::new(CountingEmbedder::default());
    let counting_dyn: Arc<dyn Embedder> = counting.clone();
    let source = PersistentEmbeddingSource::open(Arc::clone(&store), counting_dyn);
    let ids = [mem_id("r1"), mem_id("r2")];
    source.vectors(&ids).expect("cold path");
    assert_eq!(counting.calls(), 1);

    // Purge r2: it can never be served again, so its cached entry must be
    // removed from the sidecar instead of persisting forever.
    let purge_at = Timestamp::from_millis(CREATED_MS + 5_000).expect("valid timestamp");
    state
        .engine()
        .delete(&agent(AGENT), &mem_id("r2"), purge_at)
        .expect("purge succeeds");

    source.vectors(&ids).expect("after purge");

    // The journal must no longer carry r2's entry.
    let journal_bytes = std::fs::read(journal_path(&dir)).expect("journal exists");
    let replay = replay_journal(&journal_bytes).expect("journal replays");
    assert!(
        replay.cache.get(&mem_id("r2")).is_none(),
        "the purged record's entry was removed from the sidecar"
    );
    assert!(
        replay.cache.get(&mem_id("r1")).is_some(),
        "the untouched record keeps its entry"
    );
}

#[test]
fn an_identity_change_prunes_foreign_entries_from_the_sidecar() {
    let dir = tempfile::tempdir().expect("temp dir");
    let (_state, store, _clock) = seeded(&dir, &[("r1", "alpha content"), ("r2", "beta content")]);
    // r1 is cached under model-a only.
    {
        let counting = Arc::new(CountingEmbedder::default());
        let counting_dyn: Arc<dyn Embedder> = counting.clone();
        let source = PersistentEmbeddingSource::open_with_identity(
            Arc::clone(&store),
            counting_dyn,
            "model-a".to_string(),
        );
        source.vectors(&[mem_id("r1")]).expect("cold under model-a");
    }
    // Reopening under model-b can never serve model-a's entry: it must be
    // pruned (and the removal journaled) instead of persisting forever.
    let other = Arc::new(CountingEmbedder::default());
    let other_dyn: Arc<dyn Embedder> = other.clone();
    let source = PersistentEmbeddingSource::open_with_identity(
        Arc::clone(&store),
        other_dyn,
        "model-b".to_string(),
    );
    source.vectors(&[mem_id("r2")]).expect("model-b answers");
    assert_eq!(other.calls(), 1, "r2 is embedded under model-b");

    let journal_bytes = std::fs::read(journal_path(&dir)).expect("journal exists");
    let replay = replay_journal(&journal_bytes).expect("journal replays");
    assert!(
        replay.cache.get(&mem_id("r1")).is_none(),
        "the foreign-identity entry was pruned from the sidecar"
    );
    assert!(
        replay.cache.get(&mem_id("r2")).is_some(),
        "the model-b entry is kept"
    );
}

// --- R1-002 + F1/A4: the atomic-write temp name is process-unique and a
// --- failed write reclaims its own temp ---------------------------------------

#[test]
fn temp_writes_are_process_unique_not_a_fixed_suffix() {
    let dir = tempfile::tempdir().expect("temp dir");
    let (_state, store, _clock) = seeded(&dir, &[("r1", "alpha content"), ("r2", "beta content")]);
    // Make the journal path unwritable so every persist fails: with a fixed
    // temp suffix the second attempt would overwrite the first, with a
    // process-unique name each attempt gets its own — and (F1/A4) each failed
    // write reclaims its own temp instead of leaving it behind.
    std::fs::create_dir(journal_path(&dir)).expect("journal path as directory");

    // A watcher observes the temp names in flight: the window between the
    // failed rename and the reclaim is microseconds, so the observation is
    // best-effort, but any name observed must carry the process-unique form.
    let dir_path = dir.path().to_path_buf();
    let (seen_tx, seen_rx) = mpsc::channel::<String>();
    let (stop_tx, stop_rx) = mpsc::channel::<()>();
    let watcher = std::thread::spawn(move || {
        let mut seen: Vec<String> = Vec::new();
        loop {
            if stop_rx.try_recv().is_ok() {
                break;
            }
            if let Ok(entries) = std::fs::read_dir(&dir_path) {
                for entry in entries.filter_map(|entry| entry.ok()) {
                    let name = entry.file_name().to_string_lossy().into_owned();
                    if name.starts_with("store.sqlite3.embeddings.rzjc.tmp.")
                        && !seen.contains(&name)
                    {
                        seen.push(name.clone());
                        let _ = seen_tx.send(name);
                    }
                }
            }
            std::thread::yield_now();
        }
    });

    // Repeated failed persists, each through a fresh source so every batch is
    // a miss that attempts an atomic write against the unwritable journal.
    for _ in 0..10 {
        let counting = Arc::new(CountingEmbedder::default());
        let counting_dyn: Arc<dyn Embedder> = counting.clone();
        let source = PersistentEmbeddingSource::open(Arc::clone(&store), counting_dyn);
        source
            .vectors(&[mem_id("r1")])
            .expect("a persistence failure never fails the search");
    }

    stop_tx.send(()).expect("stop the watcher");
    watcher.join().expect("the watcher completes");

    // The process-unique naming pin (R1-002): every temp name observed in
    // flight carries the process id and a numeric counter, and the fixed
    // suffix is gone.
    let pid = std::process::id().to_string();
    while let Ok(name) = seen_rx.try_recv() {
        assert!(
            name != "store.sqlite3.embeddings.rzjc.tmp",
            "the fixed temp suffix is gone: {name}"
        );
        let suffix = name
            .strip_prefix("store.sqlite3.embeddings.rzjc.tmp.")
            .expect("prefix");
        let (pid_part, seq_part) = suffix
            .split_once('.')
            .unwrap_or_else(|| panic!("temp name carries pid.counter: {name}"));
        assert_eq!(
            pid_part, pid,
            "the temp name carries the process id: {name}"
        );
        assert!(
            seq_part.parse::<u64>().is_ok(),
            "the temp name carries a numeric counter: {name}"
        );
    }

    // The F1/A4 pin: after repeated failed persists NO `.tmp.*` leftovers
    // remain — the failed write reclaimed its own temp file.
    let leftovers: Vec<String> = std::fs::read_dir(dir.path())
        .expect("read dir")
        .filter_map(|entry| entry.ok())
        .map(|entry| entry.file_name().to_string_lossy().into_owned())
        .filter(|name| name.starts_with("store.sqlite3.embeddings.rzjc.tmp"))
        .collect();
    assert!(
        leftovers.is_empty(),
        "a failed atomic write reclaims its temp file, so repeated failures \
         never accumulate leftovers: {leftovers:?}"
    );
}

// --- R3-query-cache-expect: the never-fail-hard contract -----------------------

/// An embedder that violates the one-vector-per-text port contract.
struct MismatchEmbedder;

impl Embedder for MismatchEmbedder {
    fn embed(&self, texts: &[String], _role: EmbedRole) -> RetrievalResult<Vec<Vec<f32>>> {
        // Drop the trailing vector: the cardinality mismatch the ports refuse.
        let mut vectors: Vec<Vec<f32>> = texts.iter().map(|text| vector_for(text)).collect();
        vectors.pop();
        Ok(vectors)
    }

    fn name(&self) -> String {
        "mismatch-embedder".to_string()
    }
}

#[test]
fn a_cardinality_mismatch_returns_a_typed_error_not_a_panic() {
    let dir = tempfile::tempdir().expect("temp dir");
    let (_state, store, _clock) = seeded(&dir, &[("r1", "alpha content")]);
    let embedder: Arc<dyn Embedder> = Arc::new(MismatchEmbedder);
    let source = PersistentEmbeddingSource::open(Arc::clone(&store), embedder);
    let result = source.vectors(&[mem_id("r1")]);
    assert!(result.is_err(), "the cardinality mismatch refuses loudly");
    // The query cache carries the same typed-error contract (no expect panic).
    let mismatch: Arc<dyn Embedder> = Arc::new(MismatchEmbedder);
    let cached = CachedQueryEmbedder::new(mismatch);
    let query = cached.embed(&["hello".to_string()], EmbedRole::Query);
    assert!(
        query.is_err(),
        "the query cache refuses the mismatch as a typed error"
    );
}

// --- R4-journal-reload-overwrite: loaded journal frames survive a later persist

#[test]
fn journal_only_frames_survive_a_later_persist_below_compaction() {
    let dir = tempfile::tempdir().expect("temp dir");
    let (_state, store, _clock) = seeded(
        &dir,
        &[
            ("r1", "alpha content"),
            ("r2", "beta content"),
            ("r3", "gamma content"),
            ("r4", "delta content"),
        ],
    );
    let counting = Arc::new(CountingEmbedder::default());
    let counting_dyn: Arc<dyn Embedder> = counting.clone();
    // First writer: three journal-only frames, below the 64-frame threshold.
    {
        let source = PersistentEmbeddingSource::open(Arc::clone(&store), Arc::clone(&counting_dyn));
        source
            .vectors(&[mem_id("r1"), mem_id("r2"), mem_id("r3")])
            .expect("cold path");
    }
    assert_eq!(counting.calls(), 1);
    // Reopen replays the journal; the next miss batch persists below the
    // threshold and must not drop the loaded journal-only frames.
    let reopened = Arc::new(CountingEmbedder::default());
    let reopened_dyn: Arc<dyn Embedder> = reopened.clone();
    {
        let source = PersistentEmbeddingSource::open(Arc::clone(&store), Arc::clone(&reopened_dyn));
        let entries = source
            .vectors(&[mem_id("r1"), mem_id("r2"), mem_id("r3"), mem_id("r4")])
            .expect("the miss batch answers");
        assert_eq!(entries.len(), 4);
    }
    assert_eq!(reopened.calls(), 1, "only r4 is embedded");
    // A third reopen must still serve r1..r3 with zero embed calls.
    let third = Arc::new(CountingEmbedder::default());
    let third_dyn: Arc<dyn Embedder> = third.clone();
    let source = PersistentEmbeddingSource::open(Arc::clone(&store), Arc::clone(&third_dyn));
    let entries = source
        .vectors(&[mem_id("r1"), mem_id("r2"), mem_id("r3")])
        .expect("the warm path after reload");
    assert_eq!(entries.len(), 3);
    assert_eq!(
        third.calls(),
        0,
        "the loaded journal-only frames were not dropped by the later persist"
    );
}
