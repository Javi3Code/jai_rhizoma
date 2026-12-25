//! Canonical store benchmark (`rhizoma-storage`, FASE 2 T7).
//!
//! Measures the single-writer path (`Store::put`), read latency percentiles
//! (`Store::get`, current and as-of), `Store::verify`, `Store::backup`,
//! `Store::compact`, the on-disk store size and the cold-start `Store::open`
//! duration at the sizes selected by `RHIZOMA_BENCH_SIZES` (comma-separated,
//! default `1000,10000`; set `100000` explicitly to include the 100k point).
//!
//! ## Why this bench is a self-timing harness instead of Criterion
//!
//! Criterion is a workspace dependency but is **not** declared in this crate's
//! `[dev-dependencies]`, and crate manifests are outside this change's allowed
//! edit surfaces. The bench therefore measures with `std::time::Instant`
//! directly and prints one machine-readable `BENCH storage ...` line per
//! metric. To migrate it to Criterion a follow-up writer must add
//! `criterion = { workspace = true }` to `rhizoma-storage/Cargo.toml` and
//! register `[[bench]] name = "store_bench" harness = false`.
//!
//! ## Running it today
//!
//! With the default Cargo bench auto-discovery (libtest harness) the
//! measurement entry point is a `#[test]`, so it runs optimised with:
//!
//! ```text
//! cargo test --release -p rhizoma-storage --bench store_bench -- --nocapture
//! ```
//!
//! Each size uses its own fresh system temp directory (`tempfile::tempdir`),
//! removed when the measurement ends. Nothing is written inside the worktree.

use std::fs;
use std::hint::black_box;
use std::path::PathBuf;
use std::time::Instant;

use rhizoma_domain::{
    AgentId, KindBody, MemoryId, MemoryKind, MemoryRecord, Scope, SemanticBody, SourceRef,
    Timestamp,
};
use rhizoma_storage::{Store, StoreConfig};

/// Fixed vocabulary for deterministic content generation.
const WORDS: [&str; 32] = [
    "alpha", "bravo", "charlie", "delta", "echo", "foxtrot", "golf", "hotel", "india", "juliet",
    "kilo", "lima", "mike", "november", "oscar", "papa", "quebec", "romeo", "sierra", "tango",
    "uniform", "victor", "whiskey", "xray", "yankee", "zulu", "orbit", "ledger", "signal",
    "vector", "harbor", "canvas",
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

/// Deterministic content words for record `index`.
fn content(index: usize) -> String {
    let mut state = (index as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    let mut words = Vec::with_capacity(12);
    for _ in 0..12 {
        let pick = (splitmix64(&mut state) % WORDS.len() as u64) as usize;
        words.push(WORDS[pick]);
    }
    format!("record {index} {}", words.join(" "))
}

/// A valid `Semantic` record recorded at `at_ms` (the same minimal shape the
/// storage integration tests use).
fn record(index: usize, at_ms: i64) -> MemoryRecord {
    let at = Timestamp::from_millis(at_ms).expect("valid benchmark timestamp");
    let mut record = MemoryRecord::new(
        MemoryId::new(format!("rec-{index:07}")).expect("valid record id"),
        content(index),
        MemoryKind::Semantic,
        KindBody::Semantic(
            SemanticBody::new(
                "concept",
                format!("definition of record {index}"),
                None,
            )
            .expect("valid semantic body"),
        ),
        Scope::Global,
        AgentId::new("agent:bench").expect("valid agent id"),
        SourceRef::new("bench", None, None).expect("valid source"),
        at,
    )
    .expect("valid record");
    record.bi_temporal.record_time = at;
    record.updated_at = at;
    record.validate().expect("valid record");
    record
}

/// Nearest-rank percentile over an ascending-sorted nanosecond sample.
fn percentile_us(sorted_nanos: &[u64], pct: f64) -> f64 {
    if sorted_nanos.is_empty() {
        return 0.0;
    }
    let rank = ((pct / 100.0) * sorted_nanos.len() as f64).ceil() as usize;
    let index = rank.saturating_sub(1).min(sorted_nanos.len() - 1);
    sorted_nanos[index] as f64 / 1_000.0
}

fn sorted(mut samples: Vec<u64>) -> Vec<u64> {
    samples.sort_unstable();
    samples
}

fn file_len(path: &PathBuf) -> u64 {
    fs::metadata(path).map(|meta| meta.len()).unwrap_or(0)
}

/// Measures every storage metric at one record count and prints `BENCH storage`
/// lines (one per metric family) to stderr.
fn measure_size(size: usize) {
    let dir = tempfile::tempdir().expect("temp dir for the benchmark store");
    let path = dir.path().join("rhizoma.sqlite3");
    let config = StoreConfig::default();

    let base_record_time = 1_000_000_i64;
    let records: Vec<MemoryRecord> = (0..size)
        .map(|index| record(index, base_record_time + index as i64))
        .collect();

    // Establishment open: not part of any measured metric.
    let store = Store::open(&path, config.clone()).expect("open canonical store");

    // --- write phase: single writer, one put per record ---
    let mut write_samples: Vec<u64> = Vec::with_capacity(size);
    let write_start = Instant::now();
    for record in &records {
        let put_start = Instant::now();
        store.put(black_box(record)).expect("put record");
        write_samples.push(put_start.elapsed().as_nanos() as u64);
    }
    let write_elapsed = write_start.elapsed();
    let write_sorted = sorted(write_samples);
    let write_per_s = size as f64 / write_elapsed.as_secs_f64();
    println!(
        "BENCH storage size={size} metric=write_total_ms value={:.3} unit=ms",
        write_elapsed.as_secs_f64() * 1_000.0
    );
    println!(
        "BENCH storage size={size} metric=write_records_per_s value={write_per_s:.1} unit=records/s"
    );
    println!(
        "BENCH storage size={size} metric=write_p50_us value={:.2} unit=us",
        percentile_us(&write_sorted, 50.0)
    );
    println!(
        "BENCH storage size={size} metric=write_p95_us value={:.2} unit=us",
        percentile_us(&write_sorted, 95.0)
    );
    println!(
        "BENCH storage size={size} metric=write_p99_us value={:.2} unit=us",
        percentile_us(&write_sorted, 99.0)
    );

    // --- read phase: current-state `get` over a deterministic sample ---
    let read_samples_count = size.min(2_000);
    let read_stride = (size / read_samples_count).max(1);
    let mut read_samples: Vec<u64> = Vec::with_capacity(read_samples_count);
    for sample in 0..read_samples_count {
        let index = (sample * read_stride) % size;
        let id = MemoryId::new(format!("rec-{index:07}")).expect("valid record id");
        let start = Instant::now();
        let found = store.get(black_box(&id), None).expect("get record");
        read_samples.push(start.elapsed().as_nanos() as u64);
        assert!(found.is_some(), "sampled record {index} must exist");
    }
    let read_sorted = sorted(read_samples);
    println!(
        "BENCH storage size={size} metric=read_samples value={read_samples_count} unit=samples"
    );
    println!(
        "BENCH storage size={size} metric=read_p50_us value={:.2} unit=us",
        percentile_us(&read_sorted, 50.0)
    );
    println!(
        "BENCH storage size={size} metric=read_p95_us value={:.2} unit=us",
        percentile_us(&read_sorted, 95.0)
    );
    println!(
        "BENCH storage size={size} metric=read_p99_us value={:.2} unit=us",
        percentile_us(&read_sorted, 99.0)
    );

    // --- append a second version for a bounded subset to exercise as-of reads ---
    let versioned_count = size.min(1_000);
    let version_record_time = 2_000_000_i64;
    let version_start = Instant::now();
    for index in 0..versioned_count {
        let next = record(index, version_record_time);
        store.put(&next).expect("put second version");
    }
    println!(
        "BENCH storage size={size} metric=update_total_ms value={:.3} unit=ms",
        version_start.elapsed().as_secs_f64() * 1_000.0
    );
    println!(
        "BENCH storage size={size} metric=update_records value={versioned_count} unit=records"
    );

    let as_of_count = versioned_count.min(1_000);
    let as_of_query_ms = 1_500_000_i64;
    let mut as_of_samples: Vec<u64> = Vec::with_capacity(as_of_count);
    for index in 0..as_of_count {
        let id = MemoryId::new(format!("rec-{index:07}")).expect("valid record id");
        let start = Instant::now();
        let found = store
            .get(black_box(&id), Some(as_of_query_ms))
            .expect("get as-of record");
        as_of_samples.push(start.elapsed().as_nanos() as u64);
        let record = found.expect("as-of record must exist");
        assert_eq!(
            record.bi_temporal.record_time.millis(),
            base_record_time + index as i64,
            "as-of read must return the version recorded before the query instant"
        );
    }
    let as_of_sorted = sorted(as_of_samples);
    println!(
        "BENCH storage size={size} metric=as_of_samples value={as_of_count} unit=samples"
    );
    println!(
        "BENCH storage size={size} metric=as_of_p50_us value={:.2} unit=us",
        percentile_us(&as_of_sorted, 50.0)
    );
    println!(
        "BENCH storage size={size} metric=as_of_p95_us value={:.2} unit=us",
        percentile_us(&as_of_sorted, 95.0)
    );
    println!(
        "BENCH storage size={size} metric=as_of_p99_us value={:.2} unit=us",
        percentile_us(&as_of_sorted, 99.0)
    );

    // --- verify ---
    let verify_start = Instant::now();
    let report = store.verify().expect("verify store");
    let verify_elapsed = verify_start.elapsed();
    assert!(report.is_clean(), "verify must be clean: {:?}", report.problems);
    assert_eq!(report.checked_records, size, "every record must be verified");
    println!(
        "BENCH storage size={size} metric=verify_ms value={:.3} unit=ms",
        verify_elapsed.as_secs_f64() * 1_000.0
    );
    println!(
        "BENCH storage size={size} metric=verify_checked_records value={} unit=records",
        report.checked_records
    );
    println!(
        "BENCH storage size={size} metric=verify_checked_history_rows value={} unit=rows",
        report.checked_history_rows
    );

    // --- on-disk sizes before compact ---
    let wal_path = PathBuf::from(format!("{}-wal", path.display()));
    println!(
        "BENCH storage size={size} metric=store_bytes value={} unit=bytes",
        file_len(&path)
    );
    println!(
        "BENCH storage size={size} metric=wal_bytes value={} unit=bytes",
        file_len(&wal_path)
    );

    // --- backup ---
    let backup_path = dir.path().join("backup.sqlite3");
    let backup_start = Instant::now();
    store.backup(&backup_path).expect("backup store");
    let backup_elapsed = backup_start.elapsed();
    println!(
        "BENCH storage size={size} metric=backup_ms value={:.3} unit=ms",
        backup_elapsed.as_secs_f64() * 1_000.0
    );
    println!(
        "BENCH storage size={size} metric=backup_bytes value={} unit=bytes",
        file_len(&backup_path)
    );

    // --- compact ---
    let compact_start = Instant::now();
    store.compact().expect("compact store");
    let compact_elapsed = compact_start.elapsed();
    println!(
        "BENCH storage size={size} metric=compact_ms value={:.3} unit=ms",
        compact_elapsed.as_secs_f64() * 1_000.0
    );
    println!(
        "BENCH storage size={size} metric=store_bytes_after_compact value={} unit=bytes",
        file_len(&path)
    );

    // --- cold-start open of the populated store ---
    // The page cache is warm on this host (the store was just written); the
    // number is the full `Store::open` path: connection + migration check +
    // `verify` + writer actor + read pool, not an OS-cold read.
    drop(store);
    let open_start = Instant::now();
    let reopened = Store::open(&path, config.clone()).expect("first open of populated store");
    let open_first = open_start.elapsed();
    let stored = reopened.list(&Default::default()).expect("list records");
    assert_eq!(stored.len(), size, "every record must load after reopen");
    drop(reopened);

    let open_second_start = Instant::now();
    let reopened = Store::open(&path, config).expect("second open of populated store");
    let open_second = open_second_start.elapsed();
    drop(reopened);

    println!(
        "BENCH storage size={size} metric=open_first_ms value={:.3} unit=ms",
        open_first.as_secs_f64() * 1_000.0
    );
    println!(
        "BENCH storage size={size} metric=open_repeat_ms value={:.3} unit=ms",
        open_second.as_secs_f64() * 1_000.0
    );

    // Drop the fixture explicitly so the temp directory is removed before the
    // next size starts.
    drop(records);
    drop(dir);
}

/// Runs the self-timing measurement pass for every selected size.
///
/// Runs under the default libtest bench harness today:
/// `cargo test --release -p rhizoma-storage --bench store_bench -- --nocapture`.
#[allow(dead_code)]
#[test]
fn measure_storage_report() {
    for size in bench_sizes() {
        measure_size(size);
    }
}
