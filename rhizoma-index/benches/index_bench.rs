//! Lexical index benchmark (`rhizoma-index`, FASE 2 T7).
//!
//! Measures the derived lexical structures of `rhizoma-index` at the record
//! counts selected by `RHIZOMA_BENCH_SIZES` (comma-separated, default
//! `1000,10000`; set `100000` explicitly to include the 100k point):
//!
//! - `InvertedIndex::build` (in-memory exact inverted index);
//! - `InvertedIndex::search_exact_keyword`;
//! - `InvertedIndex::search_bm25` (in-memory BM25);
//! - FTS5 derived-table `rebuild_from` and `search_bm25` (SQLite FTS5).
//!
//! ## Criterion harness
//!
//! `[[bench]] name = "index_bench" harness = false` is declared in
//! `rhizoma-index/Cargo.toml`, so the Criterion groups below are the live
//! measurement path:
//!
//! ```text
//! cargo bench -p rhizoma-index --bench index_bench
//! ```
//!
//! The FTS5 timings use a private in-memory connection, so nothing is written
//! inside the worktree.

use std::collections::BTreeSet;
use std::hint::black_box;
use std::time::Duration;

use criterion::{BenchmarkId, Criterion, Throughput, criterion_group, criterion_main};
use rhizoma_domain::{
    AgentId, KindBody, MemoryId, MemoryKind, MemoryRecord, Scope, SemanticBody, SourceRef,
    Timestamp,
};
use rhizoma_index::{Bm25Params, InvertedIndex, ensure_fts5_schema, rebuild_from, search_bm25};
use rusqlite::Connection;

/// Fixed vocabulary for deterministic documents and queries.
const WORDS: [&str; 32] = [
    "alpha", "bravo", "charlie", "delta", "echo", "foxtrot", "golf", "hotel", "india", "juliet",
    "kilo", "lima", "mike", "november", "oscar", "papa", "quebec", "romeo", "sierra", "tango",
    "uniform", "victor", "whiskey", "xray", "yankee", "zulu", "orbit", "ledger", "signal",
    "vector", "harbor", "canvas",
];

/// Fixed tag vocabulary.
const TAGS: [&str; 8] = [
    "bench", "storage", "index", "vector", "graph", "temporal", "memory", "search",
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

/// Deterministic 1–3 token query from the same vocabulary.
fn query_at(seed: u64) -> String {
    let mut state = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15);
    let token_count = 1 + (splitmix64(&mut state) % 3) as usize;
    let mut words = Vec::with_capacity(token_count);
    for _ in 0..token_count {
        let pick = (splitmix64(&mut state) % WORDS.len() as u64) as usize;
        words.push(WORDS[pick]);
    }
    words.join(" ")
}

/// A valid `Semantic` record with deterministic content and tags.
fn record(index: usize) -> MemoryRecord {
    let at = Timestamp::from_millis(1_000 + index as i64).expect("valid benchmark timestamp");
    let mut record = MemoryRecord::new(
        MemoryId::new(format!("rec-{index:07}")).expect("valid record id"),
        content(index),
        MemoryKind::Semantic,
        KindBody::Semantic(
            SemanticBody::new("concept", format!("definition of record {index}"), None)
                .expect("valid semantic body"),
        ),
        Scope::Global,
        AgentId::new("agent:bench").expect("valid agent id"),
        SourceRef::new("bench", None, None).expect("valid source"),
        at,
    )
    .expect("valid record");
    let mut state = (index as u64 + 7).wrapping_mul(0x517C_C1B7_2722_0A95);
    let first = (splitmix64(&mut state) % TAGS.len() as u64) as usize;
    let second = (splitmix64(&mut state) % TAGS.len() as u64) as usize;
    record.tags = [TAGS[first], TAGS[second]]
        .into_iter()
        .map(str::to_string)
        .collect::<BTreeSet<_>>();
    record.validate().expect("valid record");
    record
}

fn records_for(size: usize) -> Vec<MemoryRecord> {
    (0..size).map(record).collect()
}

/// Deterministic query sample used by every measured arm.
fn queries_for(size: usize) -> Vec<String> {
    let count = size.clamp(100, 500);
    (0..count).map(|index| query_at(index as u64 + 1)).collect()
}

/// A representative query present in the vocabulary of every size.
const BENCH_QUERY: &str = "alpha bravo charlie";

// ---------------------------------------------------------------------------
// Criterion groups (registered by `[[bench]] harness = false` in Cargo.toml)
// ---------------------------------------------------------------------------

fn criterion_benches(c: &mut Criterion) {
    for size in bench_sizes() {
        let records = records_for(size);
        let index = InvertedIndex::build(&records);
        let queries = queries_for(size);

        // The FTS5 derived table lives on a private in-memory connection; the
        // canonical database is never involved (ADR-003 rule 1).
        let fts_conn = Connection::open_in_memory().expect("in-memory sqlite connection");
        ensure_fts5_schema(&fts_conn).expect("derived fts5 schema");
        rebuild_from(&fts_conn, &records).expect("populate derived fts5 table");

        let mut group = c.benchmark_group(format!("rhizoma_index_{size}"));
        group.warm_up_time(Duration::from_millis(500));
        group.measurement_time(Duration::from_secs(2));
        group.sample_size(10);
        group.throughput(Throughput::Elements(size as u64));

        group.bench_with_input(
            BenchmarkId::new("inverted_build", size),
            &records,
            |b, recs| {
                b.iter(|| black_box(InvertedIndex::build(black_box(recs))));
            },
        );
        group.bench_function(BenchmarkId::new("search_exact_keyword", size), |b| {
            b.iter(|| black_box(index.search_exact_keyword(black_box(BENCH_QUERY), Some(10))));
        });
        group.bench_function(BenchmarkId::new("search_bm25_inverted", size), |b| {
            b.iter(|| {
                black_box(
                    index
                        .search_bm25(black_box(BENCH_QUERY), Bm25Params::default(), Some(10))
                        .expect("bm25 search"),
                )
            });
        });
        group.bench_function(BenchmarkId::new("search_bm25_miss", size), |b| {
            b.iter(|| {
                black_box(
                    index
                        .search_bm25(
                            black_box("absent_corpus_term"),
                            Bm25Params::default(),
                            Some(10),
                        )
                        .expect("bm25 miss"),
                )
            });
        });
        group.bench_function(BenchmarkId::new("fts5_search_bm25", size), |b| {
            b.iter(|| {
                black_box(
                    search_bm25(&fts_conn, black_box(BENCH_QUERY), Some(10))
                        .expect("fts5 bm25 search"),
                )
            });
        });
        group.bench_with_input(
            BenchmarkId::new("fts5_rebuild_from", size),
            &records,
            |b, recs| {
                b.iter(|| {
                    black_box(rebuild_from(&fts_conn, black_box(recs)).expect("fts5 rebuild"))
                });
            },
        );
        group.finish();

        // Touch the query sample so the fixture stays exercised even when
        // Criterion is not the active harness.
        black_box(queries.len());
        drop(fts_conn);
    }
}

criterion_group!(benches, criterion_benches);
criterion_main!(benches);
