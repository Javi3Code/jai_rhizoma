# `rhizoma-planning` benchmark numbers record (T6, specs S8/S10)

Honest numbers per `CONTRIBUTING.md:75-88` and `docs/benchmark.md`: command,
seed, corpus (here: synthetic problem definition), host, observed timings and
artifact path. Own-scenario figures, labelled as such; no published-quality
claim, no comparative percentage claim.

## What is measured

One full `Solver::solve` call of the deterministic `GreedyFloor` over a
synthetic agent-task problem: task→step mapping on the named scale
(`WEIGHT_TO_PRIORITY_SCALE`, `STEP_COST`), topological ready-set selection
over the dependency DAG, budget accounting and content-addressed plan
construction, with a budget that fits every task (the full-fit path). The
degradation paths (budget drop, cycles, dangling ids, duplicates) are pinned
by `tests/solver.rs`, not measured here.

## The problem (own scenario, deterministic)

- Generated in-bench from the fixed seed `0x5EED_C0FF_EE00_7A5C`
  (SplitMix64, the same generator family the crate tests use): task ids,
  contents, weights in `[0.0, 1.0)` and 0–2 dependency edges per task,
  pointing only at nearer predecessors (window of 8), so the graph is a DAG
  by construction — no cycle, no absent id, no duplicate.
- Not a corpus: a reproducible synthetic input. The same seed builds the same
  problem, so every run measures the same input.
- The seed passed to `solve` is `"planning-bench-seed"`; the floor is
  seed-independent (pinned by `tests/solver.rs`), so the value only exercises
  the trait contract.
- Problem sizes measured: **100, 1 000, 10 000 tasks** (bench defaults;
  overridable with `PLANNING_BENCH_SIZES`).

## The run

- Command: `cargo bench --offline -p rhizoma-planning`
  (bench-target form: `cargo bench --offline -p rhizoma-planning --bench planning_bench`)
- Exit code: **0**; no throttling (no remote endpoint is touched — the crate
  is pure: no clock, no randomness, no I/O), one run.
- Date: 2026-12-25T15:08Z, branch `feat/planning` @ `1196ec4`.
- Host: Apple M5 Max (arm64), macOS 27.2 (Build 26B118), 18 cores,
  128 GiB RAM; rustc 1.100.1 (20ddd0171 2026-11-25, Homebrew),
  cargo 1.100.1 (3acc79c0c 2026-11-05); criterion 0.8.2, plotters backend.

## Observed timings (exactly as criterion printed them)

Criterion's `time: [a b c]` is its confidence interval around the median
(lower bound / median / upper bound); the console print carries no separate
p50/p95 rows — the percentile data lives in the artifact JSON.

| size (tasks) | time (CI) | throughput (CI) | samples | outliers |
| ---: | :--- | :--- | ---: | :--- |
| 100 | `[93.196 µs, 93.847 µs, 94.942 µs]` | `[1.0533, 1.0656, 1.0730] Melem/s` | 10 (7 480 iterations) | 2 (20%) high severe |
| 1 000 | `[1.4259 ms, 1.4390 ms, 1.4467 ms]` | `[691.25, 694.92, 701.29] Kelem/s` | 10 (495 iterations) | none |
| 10 000 | `[18.749 ms, 19.739 ms, 20.364 ms]` | `[491.06, 506.61, 533.35] Kelem/s` | 10 (55 iterations) | 2 (20%) high mild |

Criterion notes observed in the run:

- size 10 000: `Warning: Unable to complete 10 samples in 700.0ms` — the
  run extended the collection to ~1.03 s for that group; recorded as-is.
- The per-task cost falls with size (1 073 → 701 → 507 Kelem/s upper bound),
  consistent with the heap selection and plan-construction costs amortising
  differently at each scale; no extrapolation past 10 000 tasks is claimed.

## Limits

- **One run, one machine**: every figure is a point estimate (`docs/benchmark.md`
  §3/§9). No spread is claimed; a repeated-run median with min–max spread is
  what would turn these into a distribution.
- Own scenario on synthetic input: the numbers describe this floor on this
  problem shape, not any published workload.
- The 20% outlier notes on the 100 and 10 000 groups are criterion's own
  assessment of those samples; they are recorded, not hidden.

## Artifact path

Criterion artifacts (git-ignored, under the workspace `target/`):

- `target/criterion/rhizoma_planning_greedy_floor_100/solve/100/`
- `target/criterion/rhizoma_planning_greedy_floor_1000/solve/1000/`
- `target/criterion/rhizoma_planning_greedy_floor_10000/solve/10000/`

each holding `estimates.json`, `samples.json`, `raw.csv`/measurement data and
the `report/` directory. These are local output and are not committed; the
committed record is this file plus the bench source
(`rhizoma-planning/benches/planning_bench.rs`).