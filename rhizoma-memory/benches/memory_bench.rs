//! Unified memory engine benchmark (`rhizoma-memory`, FASE 3 T5b).
//!
//! Measures the FASE 3 write and read paths at the record counts selected by
//! `RHIZOMA_BENCH_SIZES` (comma-separated, default `1000,10000`; set
//! `100000` explicitly to include the 100k point):
//!
//! - `write_create` — creating a brand-new record (unique id per iteration);
//! - `write_update` — appending the next version of an existing record;
//! - `scope_check` — the ADR-011 scope authorization on the storage query layer;
//! - `retention_evaluate` — the controlled-forgetting decision (`6.4`) for one
//!   record, and `retention_apply_disabled` — the default inert path;
//! - `metamemory_readback` — kind-H readback over the stored records through
//!   `MemoryEngine::metamemory`.
//!
//! ## Criterion harness
//!
//! `[[bench]] name = "memory_bench" harness = false` is declared in
//! `rhizoma-memory/Cargo.toml`, so the Criterion groups below are the live
//! measurement path:
//!
//! ```text
//! RHIZOMA_BENCH_SIZES=1000,10000 cargo bench --offline -p rhizoma-memory --bench memory_bench
//! ```
//!
//! Every arm runs over a fresh canonical store inside a `tempfile::TempDir`
//! (system temp, removed when the directory drops), with a stepping injected
//! clock: no network, no external service, nothing written inside the worktree.

use std::hint::black_box;
use std::sync::Arc;
use std::sync::atomic::{AtomicI64, AtomicUsize, Ordering};
use std::time::Duration;

use criterion::{BenchmarkId, Criterion, Throughput, criterion_group, criterion_main};
use rhizoma_domain::{
    AgentId, Clock, EpisodicBody, KindBody, MemoryId, MemoryKind, MemoryRecord, RecordQuery,
    RetentionClass, RetentionPolicy, RhizomaSettings, Scope, ScopeAction, SemanticBody, SourceRef,
    Timestamp,
};
use rhizoma_memory::{
    MemoryEngine, RetentionConfig, RetentionPolicyEngine, lifecycle::authorize, metamemory_readback,
};
use rhizoma_storage::{Store, StoreConfig};

/// Fixed topic vocabulary for deterministic metamemory records.
const TOPICS: [&str; 8] = [
    "rust",
    "sqlite",
    "retrieval",
    "storage",
    "graph",
    "temporal",
    "context",
    "fusion",
];

/// Deterministic SplitMix64 step (same generator family as the crate tests).
fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Sizes selected by `RHIZOMA_BENCH_SIZES` (default `1000,10000`).
fn bench_sizes() -> Vec<usize> {
    let raw = std::env::var("RHIZOMA_BENCH_SIZES").unwrap_or_else(|_| "1000,10000".to_string());
    let sizes: Vec<usize> = raw
        .split(',')
        .filter_map(|part| part.trim().parse::<usize>().ok())
        .filter(|size| *size > 0)
        .collect();
    if sizes.is_empty() {
        vec![1_000, 10_000]
    } else {
        sizes
    }
}

/// A stepping injected clock: every read returns a strictly increasing instant.
struct StepClock {
    current: AtomicI64,
}

impl StepClock {
    fn new(start_ms: i64) -> Self {
        Self {
            current: AtomicI64::new(start_ms),
        }
    }
}

impl Clock for StepClock {
    fn now(&self) -> Timestamp {
        let ms = self.current.fetch_add(1, Ordering::SeqCst);
        Timestamp::from_millis(ms).expect("valid stepped instant")
    }
}

fn agent(raw: &str) -> AgentId {
    AgentId::new(raw).expect("valid agent id")
}

fn record_id(raw: String) -> MemoryId {
    MemoryId::new(raw).expect("valid record id")
}

fn source() -> SourceRef {
    SourceRef::new("bench", None, None).expect("valid source")
}

/// A deterministic `Semantic` record (kind B) at instant `at`.
fn semantic_record(index: usize, owner: &AgentId, at: Timestamp) -> MemoryRecord {
    let mut state = (index as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    let topic = TOPICS[(splitmix64(&mut state) % TOPICS.len() as u64) as usize];
    MemoryRecord::new(
        record_id(format!("rec-{index:07}")),
        format!("record {index} about {topic}"),
        MemoryKind::Semantic,
        KindBody::Semantic(
            SemanticBody::new(
                "concept",
                format!("definition {index}"),
                Some(topic.to_string()),
            )
            .expect("valid semantic body"),
        ),
        Scope::Global,
        owner.clone(),
        source(),
        at,
    )
    .expect("valid record")
}

/// A deterministic `Metamemory` record (kind H) at instant `at`.
fn metamemory_record(index: usize, owner: &AgentId, at: Timestamp) -> MemoryRecord {
    let mut state = (index as u64 + 5).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    let known = TOPICS[(splitmix64(&mut state) % TOPICS.len() as u64) as usize];
    let unknown = TOPICS[(splitmix64(&mut state) % TOPICS.len() as u64) as usize];
    MemoryRecord::new(
        record_id(format!("mem-{index:07}")),
        format!("metamemory {index}: knows {known}"),
        MemoryKind::Metamemory,
        KindBody::Metamemory(
            rhizoma_domain::MetamemoryBody::new(
                vec![known.to_string()],
                vec![unknown.to_string()],
                Some(0.25),
                Vec::new(),
            )
            .expect("valid metamemory body"),
        ),
        Scope::Global,
        owner.clone(),
        source(),
        at,
    )
    .expect("valid record")
}

/// A deterministic `Episodic` record (kind A) carrying an ephemeral retention
/// policy (TTL + compression) at instant `at`.
fn ephemeral_episode(index: usize, owner: &AgentId, at: Timestamp) -> MemoryRecord {
    let mut record = MemoryRecord::new(
        record_id(format!("ep-{index:07}")),
        format!("episode {index} of a bench session"),
        MemoryKind::Episodic,
        KindBody::Episodic(
            EpisodicBody::new(
                format!("session-{index}"),
                vec![owner.clone()],
                vec![format!("turn {index}")],
                Some("gist".to_string()),
            )
            .expect("valid episodic body"),
        ),
        Scope::Global,
        owner.clone(),
        source(),
        at,
    )
    .expect("valid record");
    record.retention_policy = RetentionPolicy::new(
        RetentionClass::Ephemeral,
        Some(Duration::from_millis(1_000)),
        Some(Duration::from_millis(500)),
    )
    .expect("valid retention policy");
    record.importance = 0.25;
    record
}

struct Bounds {
    engine: MemoryEngine,
    /// Every record the fixture created, in creation order.
    records: Vec<MemoryRecord>,
    _dir: tempfile::TempDir,
}

/// One engine fixture over a fresh temporary canonical store with `size`
/// populated records, retention automation off (the documented default).
fn fixture(size: usize, owner: &AgentId) -> Bounds {
    let dir = tempfile::tempdir().expect("temp dir in system temp");
    let path = dir.path().join("data").join("rhizoma.sqlite3");
    let store = Arc::new(Store::open(&path, StoreConfig::default()).expect("open canonical store"));
    let clock = Arc::new(StepClock::new(1_000));
    let clock_dyn: Arc<dyn Clock> = clock.clone();
    let settings = RhizomaSettings {
        local_store_path: Some(path.to_string_lossy().to_string()),
        ..RhizomaSettings::default()
    };
    let engine = MemoryEngine::new(Arc::clone(&store), clock_dyn, settings)
        .with_retention(RetentionPolicyEngine::neutral());
    let now = engine.now();
    let mut records = Vec::with_capacity(size);
    for index in 0..size {
        let record = if index % 10 == 9 {
            metamemory_record(index, owner, now)
        } else if index % 10 == 8 {
            ephemeral_episode(index, owner, now)
        } else {
            semantic_record(index, owner, now)
        };
        records.push(engine.create(owner, record).expect("create fixture record"));
    }
    Bounds {
        engine,
        records,
        _dir: dir,
    }
}

// ---------------------------------------------------------------------------
// Criterion groups (registered by `[[bench]] harness = false` in Cargo.toml)
// ---------------------------------------------------------------------------

fn criterion_benches(c: &mut Criterion) {
    let owner = agent("agent:bench");
    let other = agent("agent:other");

    // Scope authorization is a pure predicate: measure it once per policy class.
    {
        let private_own = Scope::Private(owner.clone());
        let private_other = Scope::Private(other.clone());
        let shared = Scope::shared(vec![owner.clone(), other.clone()]).expect("valid shared scope");
        let global = Scope::Global;
        let mut group = c.benchmark_group("rhizoma_memory_scope");
        group.warm_up_time(Duration::from_millis(300));
        group.measurement_time(Duration::from_millis(700));
        group.sample_size(10);
        group.bench_function("scope_check_read_global", |b| {
            b.iter(|| black_box(authorize(black_box(&global), &owner, ScopeAction::Read).is_ok()));
        });
        group.bench_function("scope_check_read_private_own", |b| {
            b.iter(|| {
                black_box(authorize(black_box(&private_own), &owner, ScopeAction::Read).is_ok())
            });
        });
        group.bench_function("scope_check_read_private_denied", |b| {
            b.iter(|| {
                black_box(authorize(black_box(&private_other), &owner, ScopeAction::Read).is_ok())
            });
        });
        group.bench_function("scope_check_write_shared", |b| {
            b.iter(|| black_box(authorize(black_box(&shared), &owner, ScopeAction::Write).is_ok()));
        });
        group.finish();
    }

    for size in bench_sizes() {
        let bounds = fixture(size, &owner);
        let engine = &bounds.engine;
        let records: &[MemoryRecord] = &bounds.records;

        let mut group = c.benchmark_group(format!("rhizoma_memory_{size}"));
        group.warm_up_time(Duration::from_millis(300));
        group.measurement_time(Duration::from_millis(700));
        group.sample_size(10);
        group.throughput(Throughput::Elements(size as u64));

        // write/create: a fresh record id per iteration (a conflict would be an
        // error, so the id must never repeat).
        let created = AtomicUsize::new(0);
        group.bench_function(BenchmarkId::new("write_create", size), |b| {
            b.iter(|| {
                let index = created.fetch_add(1, Ordering::Relaxed);
                let record = semantic_record(size + index, &owner, engine.now());
                black_box(engine.create(black_box(&owner), record).expect("create"))
            });
        });

        // write/update: append the next version of an existing record, cycling
        // over the whole populated set so the provenance chain of each record
        // stays short and the measured cost is the version append itself.
        let updated = AtomicUsize::new(0);
        let window = records.len().max(1);
        group.bench_function(BenchmarkId::new("write_update", size), |b| {
            b.iter(|| {
                let index = updated.fetch_add(1, Ordering::Relaxed) % window;
                let mut next = records[index].clone();
                next.content = format!("record {index} updated {}", index % 7);
                black_box(engine.update(black_box(&owner), next).expect("update"))
            });
        });

        // retention evaluation: the pure decision for one record.
        let retention = RetentionPolicyEngine::new(RetentionConfig {
            enabled: true,
            importance_floor: 0.5,
            max_age_ms: Some(60_000),
            summarize_after_ms: Some(30_000),
        })
        .expect("valid retention config");
        let now = engine.now();
        let evaluated = AtomicUsize::new(0);
        group.bench_function(BenchmarkId::new("retention_evaluate", size), |b| {
            b.iter(|| {
                let index = evaluated.fetch_add(1, Ordering::Relaxed) % window;
                black_box(retention.evaluate(black_box(&records[index]), now))
            });
        });

        // The default inert path of `apply_retention` (automation off).
        group.bench_function(BenchmarkId::new("retention_apply_disabled", size), |b| {
            b.iter(|| {
                black_box(
                    engine
                        .apply_retention(&owner)
                        .expect("disabled retention report"),
                )
            });
        });

        // metamemory readback (kind H) through the engine's public interface.
        let query = RecordQuery::default();
        group.bench_function(BenchmarkId::new("metamemory_readback", size), |b| {
            b.iter(|| {
                black_box(
                    engine
                        .metamemory(&owner, black_box(&query))
                        .expect("metamemory readback"),
                )
            });
        });

        // The pure readback over an in-memory slice, for a stable baseline.
        let window_slice: &[MemoryRecord] = &records[..records.len().min(1_000)];
        group.bench_function(BenchmarkId::new("metamemory_slice", size), |b| {
            b.iter(|| black_box(metamemory_readback(black_box(window_slice))));
        });

        group.finish();
        drop(bounds);
    }
}

criterion_group!(benches, criterion_benches);
criterion_main!(benches);
