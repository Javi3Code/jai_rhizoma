//! Independent verifier probes for the sidecar hardening commit bf09826.
//! Derived from the request, not from the writer's tests.

use std::sync::Arc;
use std::sync::Mutex;
use std::sync::atomic::{AtomicI64, AtomicUsize, Ordering};
use std::sync::mpsc;
use std::time::Duration;

use rhizoma_domain::{
    AgentId, Clock, EpisodicBody, KindBody, MemoryId, MemoryKind, MemoryRecord, RhizomaSettings,
    Scope, SourceRef, Timestamp,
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
struct ManualClock(AtomicI64);
impl ManualClock {
    fn new() -> Self {
        ManualClock(AtomicI64::new(CREATED_MS))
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
fn seeded(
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
/// Blocks the first batch containing a "slow" text until released.
struct SlowEmbedder {
    started_tx: mpsc::Sender<()>,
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
struct MismatchEmbedder;
impl Embedder for MismatchEmbedder {
    fn embed(&self, texts: &[String], _role: EmbedRole) -> RetrievalResult<Vec<Vec<f32>>> {
        let mut vectors: Vec<Vec<f32>> = texts.iter().map(|text| vector_for(text)).collect();
        vectors.pop();
        Ok(vectors)
    }
    fn name(&self) -> String {
        "mismatch-embedder".to_string()
    }
}
fn store_bytes(dir: &TempDir) -> Vec<u8> {
    std::fs::read(dir.path().join("store.sqlite3")).expect("store readable")
}
fn journal_path(dir: &TempDir) -> std::path::PathBuf {
    dir.path().join("store.sqlite3.embeddings.rzjc")
}
fn snapshot_path(dir: &TempDir) -> std::path::PathBuf {
    dir.path().join("store.sqlite3.embeddings.rzcs")
}

// (a) warm hit served while a slow embed is in flight — PersistentEmbeddingSource
#[test]
fn vp1_warm_hit_served_while_slow_embed_in_flight() {
    let dir = tempfile::tempdir().expect("temp dir");
    let (_state, store, _clock) = seeded(
        &dir,
        &[("r1", "fast alpha content"), ("r2", "slow beta content")],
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
    source.vectors(&[mem_id("r1")]).expect("warm r1");
    let slow_source = Arc::clone(&source);
    let slow = std::thread::spawn(move || slow_source.vectors(&[mem_id("r2")]));
    started_rx
        .recv_timeout(Duration::from_secs(5))
        .expect("slow embed starts");
    // Two consecutive warm hits must both be served while the embed is blocked.
    for attempt in 0..2 {
        let warm_source = Arc::clone(&source);
        let (done_tx, done_rx) = mpsc::channel();
        std::thread::spawn(move || {
            let result = warm_source.vectors(&[mem_id("r1")]);
            let _ = done_tx.send(result.map(|entries| entries[0].vector.clone()));
        });
        let served = done_rx.recv_timeout(Duration::from_secs(2));
        assert!(
            served.is_ok(),
            "warm hit #{attempt} served while a slow embed is in flight"
        );
        assert_eq!(served.unwrap().unwrap(), vector_for("fast alpha content"));
    }
    release_tx.send(()).expect("release");
    let slow_result = slow.join().expect("slow thread").expect("slow answers");
    assert_eq!(slow_result[0].vector, vector_for("slow beta content"));
}

// (a') warm query-cache hit served while a slow embed is in flight
#[test]
fn vp2_warm_query_hit_served_while_slow_embed_in_flight() {
    let (started_tx, started_rx) = mpsc::channel();
    let (release_tx, release_rx) = mpsc::channel();
    let slow_embedder: Arc<dyn Embedder> = Arc::new(SlowEmbedder {
        started_tx,
        release_rx: Mutex::new(release_rx),
    });
    let cached = Arc::new(CachedQueryEmbedder::new(Arc::clone(&slow_embedder)));
    cached
        .embed(&["fast query".to_string()], EmbedRole::Query)
        .expect("warm query");
    let slow_cached = Arc::new(CachedQueryEmbedder::new(Arc::clone(&slow_embedder)));
    let slow = std::thread::spawn(move || {
        slow_cached.embed(&["slow query".to_string()], EmbedRole::Query)
    });
    started_rx
        .recv_timeout(Duration::from_secs(5))
        .expect("slow query embed starts");
    let (done_tx, done_rx) = mpsc::channel();
    let warm = Arc::clone(&cached);
    std::thread::spawn(move || {
        let result = warm.embed(&["fast query".to_string()], EmbedRole::Query);
        let _ = done_tx.send(result.is_ok());
    });
    let served = done_rx.recv_timeout(Duration::from_secs(2));
    assert!(
        served.is_ok_and(|ok| ok),
        "warm query hit served while a slow embed is in flight"
    );
    release_tx.send(()).expect("release");
    slow.join().expect("slow thread").expect("slow answers");
}

// (b) two concurrent identical misses produce ONE embed batch (deterministic)
#[test]
fn vp3_two_concurrent_identical_misses_one_embed_batch() {
    let dir = tempfile::tempdir().expect("temp dir");
    let (_state, store, _clock) = seeded(&dir, &[("r1", "alpha content"), ("r2", "beta content")]);
    struct FirstCallBlocker {
        calls: AtomicUsize,
        texts: AtomicUsize,
        started_tx: mpsc::Sender<()>,
        release_rx: Mutex<mpsc::Receiver<()>>,
    }
    impl Embedder for FirstCallBlocker {
        fn embed(&self, texts: &[String], _role: EmbedRole) -> RetrievalResult<Vec<Vec<f32>>> {
            let n = self.calls.fetch_add(1, Ordering::SeqCst);
            self.texts.fetch_add(texts.len(), Ordering::SeqCst);
            if n == 0 {
                let _ = self.started_tx.send(());
                let _ = self.release_rx.lock().expect("release receiver").recv();
            }
            Ok(texts.iter().map(|text| vector_for(text)).collect())
        }
        fn name(&self) -> String {
            "first-call-blocker".to_string()
        }
    }
    let (started_tx, started_rx) = mpsc::channel();
    let (release_tx, release_rx) = mpsc::channel();
    let blocker = Arc::new(FirstCallBlocker {
        calls: AtomicUsize::new(0),
        texts: AtomicUsize::new(0),
        started_tx,
        release_rx: Mutex::new(release_rx),
    });
    let embedder: Arc<dyn Embedder> = blocker.clone();
    let source = Arc::new(PersistentEmbeddingSource::open(
        Arc::clone(&store),
        embedder,
    ));
    let ids = [mem_id("r1"), mem_id("r2")];
    let first_ids = ids.clone();
    let first_source = Arc::clone(&source);
    let first = std::thread::spawn(move || first_source.vectors(&first_ids));
    started_rx
        .recv_timeout(Duration::from_secs(5))
        .expect("first embed starts");
    // Give thread two time to reach the gate while the first embed is blocked.
    std::thread::sleep(Duration::from_millis(300));
    let second_source = Arc::clone(&source);
    let second = std::thread::spawn(move || second_source.vectors(&ids));
    std::thread::sleep(Duration::from_millis(100));
    release_tx.send(()).expect("release the first embed");
    let first_entries = first.join().expect("thread one").expect("one answers");
    let second_entries = second.join().expect("thread two").expect("two answers");
    assert_eq!(first_entries, second_entries);
    assert_eq!(
        blocker.calls.load(Ordering::SeqCst),
        1,
        "two concurrent identical misses produce ONE embed batch, got {}",
        blocker.calls.load(Ordering::SeqCst)
    );
    assert_eq!(blocker.texts.load(Ordering::SeqCst), 2);
}

// (c) after an edit no stale vector is served and the invalidation survives a reopen
#[test]
fn vp4_edit_invalidation_survives_reopen() {
    let dir = tempfile::tempdir().expect("temp dir");
    let (state, store, clock) = seeded(
        &dir,
        &[("r1", "original alpha content"), ("r2", "beta content")],
    );
    let counting = Arc::new(CountingEmbedder::default());
    let counting_dyn: Arc<dyn Embedder> = counting.clone();
    let first = {
        let source = PersistentEmbeddingSource::open(Arc::clone(&store), counting_dyn);
        source
            .vectors(&[mem_id("r1"), mem_id("r2")])
            .expect("cold path")
    };
    assert_eq!(counting.calls(), 1);
    clock.advance_to(CREATED_MS + 5_000);
    state
        .write_record(record("r1", "entirely different edited content"))
        .expect("edit write");
    let second = {
        let counting2 = Arc::new(CountingEmbedder::default());
        let counting2_dyn: Arc<dyn Embedder> = counting2.clone();
        let source = PersistentEmbeddingSource::open(Arc::clone(&store), counting2_dyn);
        let entries = source
            .vectors(&[mem_id("r1"), mem_id("r2")])
            .expect("after-edit path");
        assert_eq!(counting2.calls(), 1, "only the edited record re-embeds");
        assert_eq!(counting2.texts(), 1);
        entries
    };
    assert_ne!(
        second[0].vector, first[0].vector,
        "no stale vector after edit"
    );
    assert_eq!(second[1].vector, first[1].vector);
    // The invalidation survives a reopen: zero embeds, post-edit vector served.
    let third = Arc::new(CountingEmbedder::default());
    let third_dyn: Arc<dyn Embedder> = third.clone();
    let source = PersistentEmbeddingSource::open(Arc::clone(&store), third_dyn);
    let entries = source
        .vectors(&[mem_id("r1"), mem_id("r2")])
        .expect("reopened warm path");
    assert_eq!(third.calls(), 0, "invalidation survived the reopen");
    assert_eq!(entries[0].vector, second[0].vector);
    assert_eq!(entries[1].vector, second[1].vector);
}

// 3. journal retention, byte level: journal-only frames survive a new persist
#[test]
fn vp5_journal_only_frames_retained_byte_level() {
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
    {
        let source = PersistentEmbeddingSource::open(Arc::clone(&store), counting_dyn);
        source
            .vectors(&[mem_id("r1"), mem_id("r2"), mem_id("r3")])
            .expect("cold path");
    }
    assert_eq!(counting.calls(), 1);
    assert!(
        !snapshot_path(&dir).exists(),
        "below the threshold there is no snapshot: journal-only sidecar"
    );
    let before = std::fs::read(journal_path(&dir)).expect("journal exists");
    let replay_before = replay_journal(&before).expect("journal replays");
    assert_eq!(replay_before.cache.len(), 3);
    // Reopen + a new miss batch persists below the threshold.
    let reopened = Arc::new(CountingEmbedder::default());
    let reopened_dyn: Arc<dyn Embedder> = reopened.clone();
    {
        let source = PersistentEmbeddingSource::open(Arc::clone(&store), reopened_dyn);
        source
            .vectors(&[mem_id("r1"), mem_id("r2"), mem_id("r3"), mem_id("r4")])
            .expect("miss batch answers");
    }
    assert_eq!(reopened.calls(), 1, "only r4 embeds");
    let after = std::fs::read(journal_path(&dir)).expect("journal still exists");
    let replay_after = replay_journal(&after).expect("journal replays after the new persist");
    for id in ["r1", "r2", "r3", "r4"] {
        assert!(
            replay_after.cache.get(&mem_id(id)).is_some(),
            "the original journal-only frame for {id} survived the new persist"
        );
    }
    assert!(
        after.len() >= before.len(),
        "the journal grew, it was not overwritten with only the new frames"
    );
    // A third reopen serves everything with zero embeds.
    let third = Arc::new(CountingEmbedder::default());
    let third_dyn: Arc<dyn Embedder> = third.clone();
    let source = PersistentEmbeddingSource::open(Arc::clone(&store), third_dyn);
    source
        .vectors(&[mem_id("r1"), mem_id("r2"), mem_id("r3"), mem_id("r4")])
        .expect("warm path");
    assert_eq!(third.calls(), 0, "no re-embed after the retention persist");
}

// 4. disposability: deleting the sidecar never loses canonical data; the store
// is byte-identical across served and failed calls.
#[test]
fn vp6_disposable_sidecar_store_bytes_unchanged() {
    let dir = tempfile::tempdir().expect("temp dir");
    let (_state, store, _clock) = seeded(&dir, &[("r1", "alpha content"), ("r2", "beta content")]);
    let before = store_bytes(&dir);
    let counting = Arc::new(CountingEmbedder::default());
    let counting_dyn: Arc<dyn Embedder> = counting.clone();
    {
        let source = PersistentEmbeddingSource::open(Arc::clone(&store), counting_dyn);
        source.vectors(&[mem_id("r1"), mem_id("r2")]).expect("cold");
        source.vectors(&[mem_id("r1"), mem_id("r2")]).expect("warm");
    }
    assert_eq!(
        store_bytes(&dir),
        before,
        "served calls never touch the store"
    );
    // Delete the sidecar: derived and disposable.
    std::fs::remove_file(journal_path(&dir)).expect("journal removed");
    if snapshot_path(&dir).exists() {
        std::fs::remove_file(snapshot_path(&dir)).expect("snapshot removed");
    }
    let recompute = Arc::new(CountingEmbedder::default());
    let recompute_dyn: Arc<dyn Embedder> = recompute.clone();
    let source = PersistentEmbeddingSource::open(Arc::clone(&store), recompute_dyn);
    let entries = source
        .vectors(&[mem_id("r1"), mem_id("r2")])
        .expect("recompute after deletion");
    assert_eq!(entries.len(), 2);
    assert_eq!(
        recompute.calls(),
        1,
        "the deleted sidecar degrades to recompute"
    );
    assert_eq!(store_bytes(&dir), before, "the store is untouched");
}

// 4b. keyword floor: no embed endpoint composes no sidecar writer.
#[test]
fn vp7_keyword_floor_writes_no_sidecar() {
    let dir = tempfile::tempdir().expect("temp dir");
    let (state, _store, _clock) = seeded(&dir, &[("r1", "alpha content")]);
    let before = store_bytes(&dir);
    let result = state.search("alpha", 5).expect("keyword search answers");
    assert!(!result.results.is_empty());
    assert_eq!(store_bytes(&dir), before);
    let sidecars: Vec<String> = std::fs::read_dir(dir.path())
        .expect("read dir")
        .filter_map(|entry| entry.ok())
        .map(|entry| entry.file_name().to_string_lossy().into_owned())
        .filter(|name| name.ends_with(".rzcs") || name.ends_with(".rzjc"))
        .collect();
    assert!(
        sidecars.is_empty(),
        "the keyword floor never writes a sidecar: {sidecars:?}"
    );
}

// 5. failed atomic writes reclaim their temps (F1/A4); the in-flight temp
//    naming still carries pid.counter (R1-002) when observed.
#[test]
fn vp8_temp_names_carry_pid_and_counter() {
    let dir = tempfile::tempdir().expect("temp dir");
    let (_state, store, _clock) = seeded(&dir, &[("r1", "alpha content"), ("r2", "beta content")]);
    std::fs::create_dir(journal_path(&dir)).expect("journal path as directory");

    // A watcher observes the temp names in flight: a failed write creates the
    // temp, the rename fails, and the temp is reclaimed (F1/A4), so the only
    // window to observe the process-unique naming is between the write and
    // the reclaim.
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

    // The success-path naming pin: every temp name observed in flight carries
    // the process id and a numeric counter (R1-002). The observation is
    // best-effort — the window between the failed rename and the reclaim is
    // microseconds — but any name observed must carry the format.
    let pid = std::process::id().to_string();
    while let Ok(name) = seen_rx.try_recv() {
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

// 6. typed error on cardinality mismatch; store untouched; no cache pollution.
#[test]
fn vp9_mismatch_typed_error_store_unchanged_no_pollution() {
    let dir = tempfile::tempdir().expect("temp dir");
    let (_state, store, _clock) = seeded(&dir, &[("r1", "alpha content")]);
    let before = store_bytes(&dir);
    let embedder: Arc<dyn Embedder> = Arc::new(MismatchEmbedder);
    let source = PersistentEmbeddingSource::open(Arc::clone(&store), embedder);
    let result = source.vectors(&[mem_id("r1")]);
    assert!(result.is_err(), "the mismatch refuses as a typed error");
    assert_eq!(
        store_bytes(&dir),
        before,
        "a failed call never touches the store"
    );
    // The failed batch left no persisted entry: a fresh source re-embeds.
    let good = Arc::new(CountingEmbedder::default());
    let good_dyn: Arc<dyn Embedder> = good.clone();
    let source2 = PersistentEmbeddingSource::open(Arc::clone(&store), good_dyn);
    let entries = source2.vectors(&[mem_id("r1")]).expect("recompute");
    assert_eq!(
        good.calls(),
        1,
        "no polluted entry was persisted by the failed batch"
    );
    assert_eq!(entries[0].vector, vector_for("alpha content"));
    // The query cache carries the same typed-error contract.
    let mismatch: Arc<dyn Embedder> = Arc::new(MismatchEmbedder);
    let cached = CachedQueryEmbedder::new(mismatch);
    assert!(
        cached
            .embed(&["hello".to_string()], EmbedRole::Query)
            .is_err(),
        "the query cache refuses the mismatch as a typed error, not a panic"
    );
}
