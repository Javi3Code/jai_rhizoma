//! Adaptive retrieval benchmark (`rhizoma-retrieval`, FASE 3 T5b).
//!
//! Measures the FASE 3 retrieval engine at the record counts selected by
//! `RHIZOMA_BENCH_SIZES` (comma-separated, default `1000,10000`; set
//! `100000` explicitly to include the 100k point):
//!
//! - `plan_route` / `plan_route_batch` — query analysis plus the deterministic
//!   rule router (`RulePlanSelector`);
//! - `fusion_weighted` — the audited default weighted fusion over the pool;
//! - `dedup_find_duplicates` — the opt-in dedup stage over a bounded pool;
//! - `search_keyword_only` — full `Retriever::search` on the deterministic
//!   keyword floor (no provider, no network).
//!
//! ## Criterion harness
//!
//! `[[bench]] name = "retrieval_bench" harness = false` is declared in
//! `rhizoma-retrieval/Cargo.toml`, so the Criterion groups below are the live
//! measurement path:
//!
//! ```text
//! RHIZOMA_BENCH_SIZES=1000,10000 cargo bench --offline -p rhizoma-retrieval --bench retrieval_bench
//! ```
//!
//! The record provider is the crate's own deterministic in-memory `RecordSet`
//! and the clock is fixed, so two runs over the same input measure the same
//! computation: no network, no external service, no filesystem, no wall clock in
//! the code under measurement. The semantic and rerank arms are **not** measured
//! here: the local-first provider layer (`rhizoma-ai`) is not part of this
//! workspace and no model is simulated in a bench (rule 16).

use std::hint::black_box;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

use criterion::{BenchmarkId, Criterion, Throughput, criterion_group, criterion_main};
use rhizoma_domain::{Clock, MemoryKind, Timestamp};
use rhizoma_retrieval::{
    Capabilities, DedupCandidate, DedupConfig, FusionMode, PlanSelector, Query, RecordSet,
    Retriever, RulePlanSelector, SearchRequest, Strategy, WeightedFusion, analyze, find_duplicates,
    fuse,
};

/// Fixed vocabulary for deterministic documents and queries.
const WORDS: [&str; 32] = [
    "alpha", "bravo", "charlie", "delta", "echo", "foxtrot", "golf", "hotel", "india", "juliet",
    "kilo", "lima", "mike", "november", "oscar", "papa", "quebec", "romeo", "sierra", "tango",
    "uniform", "victor", "whiskey", "xray", "yankee", "zulu", "orbit", "ledger", "signal",
    "vector", "harbor", "canvas",
];

/// The five reference queries of `docs/architecture-evolution/ADAPTIVE_RETRIEVAL.md`
/// §3 plus a temporal, a conceptual and an identifier row: the router's own
/// decision table exercised through its public entry point.
const ROUTE_QUERIES: [&str; 8] = [
    "¿Qué significa configurar la API key?",
    "¿Dónde está definida NAN_API_KEY?",
    "¿Qué cambió en la configuración desde octubre?",
    "¿Qué proyectos utilizan el mismo proveedor?",
    "Encuentra todos los recuerdos relacionados con este proyecto.",
    "el servidor reinicia la cache",
    "configuracion del servidor y del grafo",
    "cache",
];

/// A representative query present in the vocabulary of every size.
const BENCH_QUERY: &str = "alpha bravo charlie";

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

/// Deterministic 12-word content for record `index`.
fn content(index: usize) -> String {
    let mut state = (index as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    let mut words = Vec::with_capacity(12);
    for _ in 0..12 {
        let pick = (splitmix64(&mut state) % WORDS.len() as u64) as usize;
        words.push(WORDS[pick]);
    }
    format!("record {index} {}", words.join(" "))
}

/// A fixed clock: the measurement never reads the wall clock, so two runs are
/// the same computation (reported latencies of the trace are `0.0`).
struct FixedClock;

impl Clock for FixedClock {
    fn now(&self) -> Timestamp {
        Timestamp::from_millis(1_000_000).expect("valid fixed instant")
    }
}

fn record_set(size: usize) -> RecordSet {
    let records = (0..size)
        .map(|index| {
            rhizoma_retrieval::Candidate::new(
                rhizoma_domain::MemoryId::new(format!("rec-{index:07}")).expect("valid record id"),
                content(index),
                MemoryKind::Semantic,
            )
        })
        .collect();
    RecordSet::new(records)
}

/// Deterministic vocabulary queries used by the search arms: 2–3 tokens drawn
/// from the same fixed vocabulary as the documents, so a keyword-floor search
/// finds a real pool instead of an explainable empty.
fn search_requests(size: usize) -> Vec<SearchRequest> {
    let count = size.clamp(16, 64);
    (0..count)
        .map(|index| {
            let mut state = (index as u64 + 11).wrapping_mul(0x9E37_79B9_7F4A_7C15);
            let token_count = 2 + (splitmix64(&mut state) % 2) as usize;
            let mut words = Vec::with_capacity(token_count);
            for _ in 0..token_count {
                let pick = (splitmix64(&mut state) % WORDS.len() as u64) as usize;
                words.push(WORDS[pick]);
            }
            SearchRequest::new(words.join(" "))
        })
        .collect()
}

/// A bounded dedup pool: `pool` candidates, every fourth a near-duplicate of the
/// one before it, so the stage has real groups to close.
fn dedup_pool(pool: usize) -> Vec<DedupCandidate> {
    (0..pool)
        .map(|index| {
            let base = if index % 4 == 1 { index - 1 } else { index };
            DedupCandidate {
                id: rhizoma_domain::MemoryId::new(format!("rec-{base:07}")).expect("valid id"),
                content: content(base),
                hybrid_score: 1.0 - (index as f64 / pool.max(1) as f64),
            }
        })
        .collect()
}

// ---------------------------------------------------------------------------
// Criterion groups (registered by `[[bench]] harness = false` in Cargo.toml)
// ---------------------------------------------------------------------------

fn criterion_benches(c: &mut Criterion) {
    let clock = FixedClock;
    let selector = RulePlanSelector::new();
    let caps = Capabilities::keyword_only();
    let weights = WeightedFusion::default();
    let route_features: Vec<_> = ROUTE_QUERIES.iter().map(|query| analyze(query)).collect();

    // Plan routing and fusion are pool/corpus-size independent; measure them in
    // their own group once so the corpus groups stay about the corpus.
    {
        let mut group = c.benchmark_group("rhizoma_retrieval_route");
        group.warm_up_time(Duration::from_millis(500));
        group.measurement_time(Duration::from_secs(1));
        group.sample_size(10);
        group.bench_function("plan_route_single", |b| {
            let query = Query::with_default_top_k(BENCH_QUERY);
            let features = analyze(BENCH_QUERY);
            b.iter(|| {
                let plan = selector.select(black_box(&query), black_box(&features), &caps);
                black_box(plan.rule_id)
            });
        });
        group.bench_function("plan_route_batch_8", |b| {
            let queries: Vec<Query> = ROUTE_QUERIES
                .iter()
                .map(|text| Query::with_default_top_k(*text))
                .collect();
            b.iter(|| {
                let mut decisions = Vec::with_capacity(queries.len());
                for (query, features) in queries.iter().zip(&route_features) {
                    let plan = selector.select(black_box(query), black_box(features), &caps);
                    decisions.push((plan.rule_id, plan.strategies[0]));
                }
                black_box(decisions)
            });
        });
        group.finish();
    }

    {
        let pool = 1_000_usize;
        let keyword: Vec<f64> = (0..pool)
            .map(|index| ((index % 97) as f64) / 97.0)
            .collect();
        let semantic: Vec<f64> = (0..pool)
            .map(|index| ((index * 7 % 89) as f64) / 89.0)
            .collect();
        let rerank: Vec<f64> = (0..pool)
            .map(|index| ((index * 13 % 83) as f64) / 83.0)
            .collect();

        let mut group = c.benchmark_group("rhizoma_retrieval_fusion");
        group.warm_up_time(Duration::from_millis(500));
        group.measurement_time(Duration::from_secs(1));
        group.sample_size(10);
        group.throughput(Throughput::Elements(pool as u64));
        group.bench_function(BenchmarkId::new("fusion_weighted", pool), |b| {
            b.iter(|| {
                black_box(
                    fuse(
                        FusionMode::Weighted,
                        &weights,
                        black_box(&keyword),
                        black_box(&semantic),
                        black_box(&rerank),
                    )
                    .expect("weighted fusion"),
                )
            });
        });
        group.bench_function(BenchmarkId::new("fusion_rrf", pool), |b| {
            b.iter(|| {
                black_box(
                    fuse(
                        FusionMode::ReciprocalRank,
                        &weights,
                        black_box(&keyword),
                        black_box(&semantic),
                        black_box(&rerank),
                    )
                    .expect("rrf fusion"),
                )
            });
        });
        group.finish();

        let dedup_config = DedupConfig::default();
        let dedup = dedup_pool(200);
        let mut group = c.benchmark_group("rhizoma_retrieval_dedup");
        group.warm_up_time(Duration::from_millis(300));
        group.measurement_time(Duration::from_secs(1));
        group.sample_size(10);
        group.throughput(Throughput::Elements(dedup.len() as u64));
        group.bench_function(
            BenchmarkId::new("dedup_find_duplicates", dedup.len()),
            |b| {
                b.iter(|| {
                    black_box(
                        find_duplicates(black_box(&dedup), &dedup_config)
                            .expect("valid dedup config"),
                    )
                });
            },
        );
        group.finish();
    }

    for size in bench_sizes() {
        let records = record_set(size);
        let counter = AtomicUsize::new(0);
        let requests = search_requests(size);
        let request_count = requests.len();

        let mut group = c.benchmark_group(format!("rhizoma_retrieval_{size}"));
        group.warm_up_time(Duration::from_millis(500));
        group.measurement_time(Duration::from_secs(1));
        group.sample_size(10);
        group.throughput(Throughput::Elements(size as u64));

        group.bench_function(BenchmarkId::new("search_keyword_only", size), |b| {
            let retriever = Retriever {
                selector: &selector,
                records: &records,
                embedder: None,
                reranker: None,
                vectors: None,
                graph: None,
                capabilities: caps,
                clock: &clock,
            };
            b.iter(|| {
                let next = counter.fetch_add(1, Ordering::Relaxed);
                let result = retriever.search(black_box(&requests[next % request_count]));
                black_box(result.results.len())
            });
        });

        // A keyword-floor search on a vocabulary token every record shares: the
        // pool is never empty, so the measured arm is the full pipeline
        // (candidates, keyword signal, gate, fusion, tiers, selection).
        group.bench_function(BenchmarkId::new("search_shared_term", size), |b| {
            let retriever = Retriever {
                selector: &selector,
                records: &records,
                embedder: None,
                reranker: None,
                vectors: None,
                graph: None,
                capabilities: caps,
                clock: &clock,
            };
            let request = SearchRequest::new(BENCH_QUERY).with_strategy(Strategy::LexicalOnly);
            b.iter(|| {
                let result = retriever.search(black_box(&request));
                black_box(result.results.len())
            });
        });
        group.finish();
    }
}

criterion_group!(benches, criterion_benches);
criterion_main!(benches);
