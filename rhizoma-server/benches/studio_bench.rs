//! Light Studio/observability benchmark (FASE 8), stdlib-only instrumentation.
//!
//! Measures the required FASE 8 scenario at 10,000 records over a fresh
//! temporary canonical store:
//!
//! - Studio API latency through `routes::dispatch_get`: paged episode list
//!   (`/api/episodes?limit=50&offset=0`), `/api/graph`, `/api/timeline`;
//! - Studio HTML render time and the compiled-in bundle size;
//! - retrieval latency (`search` and `retrieval-explain`) and the trace build
//!   overhead of the per-stage `RetrievalTrace` artifact.
//!
//! The scenario is deterministic: the record corpus comes from a fixed word
//! vocabulary, the clock is fixed and the iteration counts are constant. No
//! network, no external service, no criterion dependency: samples are timed
//! with `std::time::Instant` and reported as the median of the fixed samples.

use std::fs;
use std::hint::black_box;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use rhizoma_domain::{
    AgentId, Clock, EpisodicBody, KindBody, MemoryId, MemoryKind, MemoryRecord, Scope, SourceRef,
    Timestamp,
};
use rhizoma_observability::{RetrievalTrace, TraceStageName};
use rhizoma_server::params::QueryParams;
use rhizoma_server::routes::dispatch_get;
use rhizoma_server::studio::studio_html;
use rhizoma_server::studio_assets;
use rhizoma_server::{AdminReport, AppState, ServerConfig, ServerFacts};

/// Fixed record count of the required FASE 8 light benchmark scenario.
const RECORDS: usize = 10_000;
/// Fixed number of latency samples collected per measured Studio API route.
const API_SAMPLES: usize = 5;
/// Fixed number of HTML render samples.
const HTML_SAMPLES: usize = 200;
/// Fixed number of trace build samples.
const TRACE_SAMPLES: usize = 500;
/// Fixed number of retrieval samples.
const RETRIEVAL_SAMPLES: usize = 5;
/// Fixed base record instant (milliseconds since the Unix epoch).
const CREATED_BASE_MS: i64 = 1_600_000_000_000;
/// Fixed query used by the retrieval and trace arms.
const QUERY: &str = "alpha bravo charlie";

/// Fixed vocabulary for deterministic documents.
const WORDS: [&str; 32] = [
    "alpha", "bravo", "charlie", "delta", "echo", "foxtrot", "golf", "hotel", "india", "juliet",
    "kilo", "lima", "mike", "november", "oscar", "papa", "quebec", "romeo", "sierra", "tango",
    "uniform", "victor", "whiskey", "xray", "yankee", "zulu", "orbit", "ledger", "signal",
    "vector", "harbor", "canvas",
];

/// Fixed clock: the measured code never reads the wall clock.
struct FixedClock;

impl Clock for FixedClock {
    fn now(&self) -> Timestamp {
        Timestamp::from_millis(CREATED_BASE_MS).expect("valid fixed instant")
    }
}

/// Scratch directory outside the worktree, removed on drop.
struct ScratchDir(PathBuf);

impl ScratchDir {
    fn create() -> Self {
        let unique = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|duration| duration.as_nanos())
            .unwrap_or(0);
        let path = std::env::temp_dir().join(format!(
            "rhizoma-studio-bench-{}-{unique}",
            std::process::id()
        ));
        fs::create_dir_all(&path).expect("create scratch directory");
        Self(path)
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for ScratchDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

/// Deterministic SplitMix64 step for the corpus vocabulary.
fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Deterministic 12-word content for record `index`, including the query terms
/// on every fourth row so the keyword paths have real candidates to score.
fn content(index: usize) -> String {
    let mut state = (index as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    let mut words = Vec::with_capacity(12);
    if index % 4 == 0 {
        words.push("alpha".to_string());
        words.push("bravo".to_string());
        words.push("charlie".to_string());
    }
    while words.len() < 12 {
        let pick = (splitmix64(&mut state) % WORDS.len() as u64) as usize;
        words.push(WORDS[pick].to_string());
    }
    format!("record {index} {}", words.join(" "))
}

fn record(index: usize) -> MemoryRecord {
    MemoryRecord::new(
        MemoryId::new(format!("rec-{index:06}")).expect("valid record id"),
        content(index),
        MemoryKind::Episodic,
        KindBody::Episodic(
            EpisodicBody::new(
                "bench-session",
                vec![AgentId::new("local").expect("valid agent id")],
                vec!["turn".to_string()],
                None,
            )
            .expect("valid episodic body"),
        ),
        Scope::Global,
        AgentId::new("local").expect("valid agent id"),
        SourceRef::new("rhizoma", None, None).expect("valid source"),
        Timestamp::from_millis(CREATED_BASE_MS + index as i64).expect("valid timestamp"),
    )
    .expect("valid record")
}

fn median(samples: &mut [f64]) -> f64 {
    samples.sort_by(f64::total_cmp);
    samples[samples.len() / 2]
}

fn measure_ms(samples: usize, mut operation: impl FnMut()) -> f64 {
    let mut timings = Vec::with_capacity(samples);
    for _ in 0..samples {
        let started = Instant::now();
        operation();
        timings.push(started.elapsed().as_secs_f64() * 1_000.0);
    }
    median(&mut timings)
}

fn measure_us(samples: usize, mut operation: impl FnMut()) -> f64 {
    let mut timings = Vec::with_capacity(samples);
    for _ in 0..samples {
        let started = Instant::now();
        operation();
        timings.push(started.elapsed().as_secs_f64() * 1_000_000.0);
    }
    median(&mut timings)
}

fn facts() -> ServerFacts {
    ServerFacts {
        host: "127.0.0.1".to_string(),
        admin: AdminReport::new(false),
    }
}

fn route_params(query: &str) -> QueryParams {
    QueryParams::parse(Some(query))
}

fn main() {
    let scratch = ScratchDir::create();
    let store_path = scratch.path().join("store.sqlite3");
    let config = ServerConfig::new(&store_path).with_clock(Arc::new(FixedClock));
    let state = AppState::open(&config).expect("bench store opens");

    let seed_started = Instant::now();
    for index in 0..RECORDS {
        state.store().put(&record(index)).expect("bench seed put");
    }
    let seed_ms = seed_started.elapsed().as_secs_f64() * 1_000.0;

    let facts = facts();
    let episodes_params = route_params("limit=50&offset=0");
    let explain_params = route_params("query=alpha%20bravo%20charlie&max_items=10");

    let episodes_ms = measure_ms(API_SAMPLES, || {
        let reply = dispatch_get(&state, "/api/episodes", &episodes_params, &facts)
            .expect("paged episodes route");
        black_box(reply);
    });
    let graph_ms = measure_ms(API_SAMPLES, || {
        let reply =
            dispatch_get(&state, "/api/graph", &QueryParams::default(), &facts).expect("graph route");
        black_box(reply);
    });
    let timeline_ms = measure_ms(API_SAMPLES, || {
        let reply = dispatch_get(&state, "/api/timeline", &QueryParams::default(), &facts)
            .expect("timeline route");
        black_box(reply);
    });

    let html_us = measure_us(HTML_SAMPLES, || {
        black_box(studio_html());
    });
    let bundle = studio_assets::assets();
    let bundle_bytes: usize = bundle.iter().map(|asset| asset.body.len()).sum();

    let search_ms = measure_ms(RETRIEVAL_SAMPLES, || {
        let result = state.search(QUERY, 10).expect("bench keyword search");
        black_box(result.results.len());
    });
    let explain_ms = measure_ms(RETRIEVAL_SAMPLES, || {
        let reply = dispatch_get(&state, "/api/retrieval-explain", &explain_params, &facts)
            .expect("bench retrieval explain");
        black_box(reply);
    });
    let retrieval_trace_ms = measure_ms(RETRIEVAL_SAMPLES, || {
        let reply = dispatch_get(&state, "/api/retrieval-trace", &explain_params, &facts)
            .expect("bench retrieval trace route");
        black_box(reply);
    });

    let scoring_scores: Vec<(String, f64)> = (0..10)
        .map(|index| (format!("rec-{index:06}"), f64::from((10 - index) as u32)))
        .collect();
    let trace_build_us = measure_us(TRACE_SAMPLES, || {
        let mut trace = RetrievalTrace::new(QUERY, false, false);
        trace
            .stage(TraceStageName::Candidates, 0.1, RECORDS, &[])
            .stage(TraceStageName::Scoring, 0.2, 10, &scoring_scores)
            .stage(TraceStageName::Ranking, 0.05, 10, &scoring_scores)
            .count("matched", 10)
            .count("returned", 10)
            .count("capped", 0)
            .digest("query", QUERY);
        black_box(serde_json::to_value(&trace).expect("trace serializes"));
    });

    println!(
        "rhizoma_studio_bench records={RECORDS} seed_ms={seed_ms:.3} \
         store_bytes={}",
        fs::metadata(&store_path).map(|meta| meta.len()).unwrap_or(0)
    );
    println!(
        "rhizoma_studio_bench api_paged_episodes_median_ms={episodes_ms:.3} \
         samples={API_SAMPLES}"
    );
    println!(
        "rhizoma_studio_bench api_graph_median_ms={graph_ms:.3} samples={API_SAMPLES}"
    );
    println!(
        "rhizoma_studio_bench api_timeline_median_ms={timeline_ms:.3} samples={API_SAMPLES}"
    );
    println!(
        "rhizoma_studio_bench html_render_median_us={html_us:.3} \
         bundle_bytes={bundle_bytes} samples={HTML_SAMPLES}"
    );
    println!(
        "rhizoma_studio_bench retrieval_search_median_ms={search_ms:.3} \
         retrieval_explain_median_ms={explain_ms:.3} \
         retrieval_trace_route_median_ms={retrieval_trace_ms:.3} samples={RETRIEVAL_SAMPLES}"
    );
    println!(
        "rhizoma_studio_bench retrieval_trace_build_median_us={trace_build_us:.3} \
         samples={TRACE_SAMPLES}"
    );
}
