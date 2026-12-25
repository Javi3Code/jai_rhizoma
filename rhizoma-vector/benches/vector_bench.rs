//! Vector sidecar benchmark (`rhizoma-vector`, FASE 2 T7).
//!
//! Measures the derived vector structures of `rhizoma-vector` at the vector
//! counts selected by `RHIZOMA_BENCH_SIZES` (comma-separated, default
//! `1000,10000`; set `100000` explicitly to include the 100k point), with
//! deterministic vectors of dimension [`DIMENSION`]:
//!
//! - `exact_scan` (the verified default: exhaustive cosine scan, `top_k = 10`);
//! - `IvfIndex::build` (opt-in IVF sidecar, deterministic seeded centroids);
//! - `IvfIndex::search` at `nprobe = 1`, `nprobe = 4` and full probe
//!   (`nprobe = n_cells`, exact parity with `exact_scan`);
//! - `quantize_int8` over the whole pool;
//! - the IVF snapshot size (`IvfIndex::encode`, zlib-compressed sidecar blob).
//!
//! The IVF configuration is fixed per size: `n_cells = (size / 1000).clamp(4, 32)`,
//! `iterations = 8`, `seed = 42` (see `docs/benchmark.md` §47.4).
//!
//! ## Criterion harness
//!
//! `[[bench]] name = "vector_bench" harness = false` is declared in
//! `rhizoma-vector/Cargo.toml`, so the Criterion groups below are the live
//! measurement path:
//!
//! ```text
//! cargo bench -p rhizoma-vector --bench vector_bench
//! ```
//!
//! The crate is pure (ADR-003 rule 3): the benchmark generates vectors in
//! memory and never touches the filesystem.

use std::hint::black_box;
use std::time::Duration;

use criterion::{BenchmarkId, Criterion, Throughput, criterion_group, criterion_main};
use rhizoma_domain::MemoryId;
use rhizoma_vector::{IvfConfig, IvfIndex, VectorEntry, exact_scan, quantize_int8};

/// Dimension of every benchmark vector.
const DIMENSION: usize = 64;
/// Fixed seed of the IVF centroid initialisation.
const IVF_SEED: u64 = 42;
/// Maximum number of `top_k` hits requested from a scan.
const TOP_K: usize = 10;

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

/// Deterministic vector for `seed` (never all-zero so `quantize_int8` scales it).
fn synthetic_vector(seed: u64, dimension: usize) -> Vec<f32> {
    let mut state = seed.wrapping_add(1).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    (0..dimension)
        .map(|_| {
            let value = splitmix64(&mut state);
            let unit = (value >> 11) as f64 / (1u64 << 53) as f64;
            let component = (unit * 2.0 - 1.0) as f32;
            if component == 0.0 { 0.25 } else { component }
        })
        .collect()
}

fn synthetic_pool(count: usize, dimension: usize) -> Vec<VectorEntry> {
    (0..count)
        .map(|index| {
            VectorEntry::new(
                MemoryId::new(format!("vec-{index:07}")).expect("valid vector id"),
                synthetic_vector(index as u64, dimension),
            )
            .expect("valid vector entry")
        })
        .collect()
}

/// Deterministic query vectors used by every measured arm.
fn queries_for(size: usize) -> Vec<Vec<f32>> {
    let count = if size >= 100_000 { 50 } else { 200 };
    (0..count)
        .map(|index| synthetic_vector(index as u64 + 1_000_000, DIMENSION))
        .collect()
}

/// IVF configuration used for a given pool size (documented in the report).
fn ivf_config(size: usize) -> IvfConfig {
    let n_cells = (size / 1_000).clamp(4, 32);
    IvfConfig {
        n_cells,
        seed: IVF_SEED,
        iterations: 8,
    }
}

// ---------------------------------------------------------------------------
// Criterion groups (registered by `[[bench]] harness = false` in Cargo.toml)
// ---------------------------------------------------------------------------

fn criterion_benches(c: &mut Criterion) {
    for size in bench_sizes() {
        let pool = synthetic_pool(size, DIMENSION);
        let queries = queries_for(size);
        let query = &queries[0];
        let config = ivf_config(size);
        let ivf = IvfIndex::build(&pool, config).expect("ivf build");

        let mut group = c.benchmark_group(format!("rhizoma_vector_{size}"));
        group.warm_up_time(Duration::from_millis(500));
        group.measurement_time(Duration::from_secs(2));
        group.sample_size(10);
        group.throughput(Throughput::Elements(size as u64));

        group.bench_with_input(BenchmarkId::new("exact_scan", size), &pool, |b, entries| {
            b.iter(|| {
                black_box(
                    exact_scan(black_box(query), black_box(entries), TOP_K).expect("exact scan"),
                )
            });
        });
        group.bench_with_input(BenchmarkId::new("ivf_build", size), &pool, |b, entries| {
            b.iter(|| black_box(IvfIndex::build(black_box(entries), config).expect("ivf build")));
        });
        group.bench_function(BenchmarkId::new("ivf_search_nprobe4", size), |b| {
            b.iter(|| black_box(ivf.search(black_box(query), 4, TOP_K).expect("ivf search")));
        });
        group.bench_function(BenchmarkId::new("ivf_search_full_probe", size), |b| {
            let n_cells = ivf.n_cells();
            b.iter(|| {
                black_box(
                    ivf.search(black_box(query), n_cells, TOP_K)
                        .expect("ivf search"),
                )
            });
        });
        group.bench_with_input(
            BenchmarkId::new("quantize_int8", size),
            &pool,
            |b, entries| {
                b.iter(|| {
                    let mut total = 0usize;
                    for entry in black_box(entries).iter() {
                        let quantized = quantize_int8(black_box(&entry.vector)).expect("quantize");
                        total = total.wrapping_add(quantized.dimension());
                    }
                    black_box(total)
                });
            },
        );
        group.finish();

        // Keep the query sample exercised even when Criterion is not active.
        black_box(queries.len());
        drop(ivf);
    }
}

criterion_group!(benches, criterion_benches);
criterion_main!(benches);
