//! Deterministic solver-floor benchmark (`rhizoma-planning`, T6, specs S8/S10).
//!
//! Measures the deterministic [`GreedyFloor`] solving a reproducible synthetic
//! agent-task problem at the sizes selected by `PLANNING_BENCH_SIZES`
//! (comma-separated task counts, default `100,1000,10000`):
//!
//! - `solve` — one full [`Solver::solve`] call over the whole synthetic
//!   problem: task→step mapping, topological ready-set selection over the
//!   dependency DAG, budget accounting and content-addressed plan
//!   construction, with a budget that fits every task (the full-fit path;
//!   the degradation paths are pinned by `tests/solver.rs`, not measured
//!   here).
//!
//! ## Own scenario, no quality claim
//!
//! The problem is an own-scenario synthetic DAG generated deterministically
//! from the fixed [`SEED`] below (SplitMix64, the same generator family the
//! crate tests and `rhizoma-memory` use): task ids, contents, weights and
//! backward-only dependency edges. It is not a corpus and carries no
//! published-quality claim — the numbers describe this floor on this problem
//! shape on this machine, nothing more (`CONTRIBUTING.md:75-88`, S10).
//!
//! ## Criterion harness
//!
//! `[[bench]] name = "planning_bench" harness = false` is declared in
//! `rhizoma-planning/Cargo.toml`, so the Criterion group below is the live
//! measurement path:
//!
//! ```text
//! cargo bench --offline -p rhizoma-planning --bench planning_bench
//! ```
//!
//! Pure by construction: the fixture is built once from the fixed seed, the
//! floor never reads a clock or system randomness, and nothing is written
//! inside the worktree (Criterion's own artifacts live under the git-ignored
//! `target/criterion/`).

use std::hint::black_box;
use std::time::Duration;

use criterion::{BenchmarkId, Criterion, Throughput, criterion_group, criterion_main};
use rhizoma_domain::time::{Granularity, TimeRange, Timestamp};
use rhizoma_intelligence::feedback::FeedbackParams;
use rhizoma_memory::prospective::{IntentionStatus, TriggerKind};
use rhizoma_planning::bridge::{PlanningProblem, PlanningTask};
use rhizoma_planning::solver::{GreedyFloor, STEP_COST, Solver};

/// The fixed generation seed (data, never system randomness): the same seed
/// builds the same synthetic problem, so every run measures the same input.
const SEED: u64 = 0x5EED_C0FF_EE00_7A5C;

/// The seed passed to [`Solver::solve`] as data. The deterministic floor is
/// seed-independent (pinned by `tests/solver.rs`); the value exists so the
/// call site exercises the trait contract, and changing it changes nothing.
const SOLVE_SEED: &str = "planning-bench-seed";

/// The injected reference instant (data, never a clock): 2025-06-15T13:26:40Z,
/// the same pinned instant the crate's fixtures use.
const NOW_MILLIS: i64 = 1_749_994_000_000;

/// The dependency window: a task may depend on at most this many of its
/// nearest predecessors, keeping the DAG shallow and the selection realistic.
const DEP_WINDOW: usize = 8;

/// Deterministic SplitMix64 step (same generator family as the crate tests).
fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Sizes selected by `PLANNING_BENCH_SIZES` (default `100,1000,10000`).
fn bench_sizes() -> Vec<usize> {
    let raw =
        std::env::var("PLANNING_BENCH_SIZES").unwrap_or_else(|_| "100,1000,10000".to_string());
    let sizes: Vec<usize> = raw
        .split(',')
        .filter_map(|part| part.trim().parse::<usize>().ok())
        .filter(|size| *size > 0)
        .collect();
    if sizes.is_empty() {
        vec![100, 1_000, 10_000]
    } else {
        sizes
    }
}

/// Builds the synthetic problem deterministically from [`SEED`]: `size`
/// pending agent tasks, each with a scored weight in `[0.0, 1.0)` and 0–2
/// dependency edges pointing only at nearer predecessors (so the graph is a
/// DAG by construction — no cycle, no absent id, no duplicate).
fn synthetic_problem(size: usize) -> PlanningProblem {
    let mut state = SEED;
    let now = Timestamp::from_millis(NOW_MILLIS).expect("timestamp within the documented range");
    let window = TimeRange::new(
        Some(now),
        Some(Timestamp::from_millis(NOW_MILLIS + 3_600_000).expect("timestamp within range")),
        Granularity::Instant,
    )
    .expect("valid window");

    let mut tasks = Vec::with_capacity(size);
    for index in 0..size {
        let weight = (splitmix64(&mut state) % 10_000) as f64 / 10_000.0;
        let dep_count = (splitmix64(&mut state) % 3) as usize;
        let mut depends_on = Vec::with_capacity(dep_count);
        let first = index.saturating_sub(DEP_WINDOW);
        let mut picked = 0;
        let mut guard = 0;
        while picked < dep_count && first + picked <= index {
            let candidate = first + (splitmix64(&mut state) % (index - first + 1) as u64) as usize;
            if candidate < index && !depends_on.contains(&candidate) {
                depends_on.push(candidate);
                picked += 1;
            }
            guard += 1;
            if guard > 64 {
                break;
            }
        }
        depends_on.sort_unstable();
        depends_on.dedup();
        tasks.push(PlanningTask {
            id: format!("task-{index:05}"),
            content: format!("synthetic agent task {index}"),
            trigger_kind: TriggerKind::At,
            due_at: Some(format!("{}ms", NOW_MILLIS + 60_000)),
            event: None,
            status: IntentionStatus::Pending,
            scope: Some("bench".to_string()),
            weight,
            depends_on: depends_on
                .into_iter()
                .map(|dep| format!("task-{dep:05}"))
                .collect(),
        });
    }

    PlanningProblem {
        now,
        window,
        tasks,
        feedback: FeedbackParams::NEUTRAL,
    }
}

// ---------------------------------------------------------------------------
// Criterion group (registered by `[[bench]] harness = false` in Cargo.toml)
// ---------------------------------------------------------------------------

fn criterion_benches(c: &mut Criterion) {
    for size in bench_sizes() {
        // The budget fits every task exactly (`STEP_COST` per step, summed in
        // exact integer-valued f64): the measured path is the full-fit solve,
        // never the budget-degradation drop.
        let budget = size as f64 * STEP_COST;
        let floor = GreedyFloor::new(budget).expect("valid budget for the full-fit path");
        let problem = synthetic_problem(size);

        let mut group = c.benchmark_group(format!("rhizoma_planning_greedy_floor_{size}"));
        group.warm_up_time(Duration::from_millis(300));
        group.measurement_time(Duration::from_millis(700));
        group.sample_size(10);
        group.throughput(Throughput::Elements(size as u64));
        group.bench_function(BenchmarkId::new("solve", size), |b| {
            b.iter(|| {
                let (plan, degradation) = floor.solve(black_box(&problem), SOLVE_SEED);
                // Guard: the measured path must be the full-fit solve.
                assert!(
                    degradation.is_none(),
                    "unexpected degradation on the full-fit path: {degradation:?}"
                );
                black_box(plan)
            });
        });
        group.finish();
    }
}

criterion_group!(benches, criterion_benches);
criterion_main!(benches);
