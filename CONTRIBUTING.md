# Contributing to Rhizoma

This document covers the 19-crate Rust workspace. The Python implementation was retired
on 2026-12-25. New contributions target Rust; see the [README](README.md) for the current
release and local installation instructions.

## Test-first: RED / GREEN / PRESERVE

Every behaviour change follows the three-step discipline:

1. **RED** — write the failing test first and record it failing.
2. **GREEN** — implement the minimum that makes it pass.
3. **PRESERVE** — keep the pins: contract-freeze tests (tool schemas, result keys, reason
   vocabulary, CLI exit codes, export schema ids) must stay green; a pin is never weakened,
   skipped or deleted to make a change pass.

A phase is complete only when a capability is implemented, tested and measured where the
measurement applies — never when it merely compiles or has an interface.

## Commits

- **Conventional Commits**: `feat:`, `fix:`, `test:`, `docs:`, `refactor:`, `perf:`, `chore:`
  with an optional scope (crate name, e.g. `feat(sync): ...`).
- **Work-unit commits**: one reviewable unit per commit — code and its tests and docs together;
  never a mixed commit that changes behaviour and reformats unrelated files.
- Do not commit or push on someone else's behalf; the owner decides cut-over and retirement.

## Rust rules

```bash
cargo fmt --check
cargo clippy --locked --offline --workspace --all-targets -- -D warnings
cargo test --locked --offline --workspace
```

All three must be green for the touched crates before a change is proposed. `--offline` is not
optional: the committed `Cargo.lock` plus a populated cargo cache is the build contract, and a
change that requires a network fetch is a change to the dependency policy, not to a test run.

- **MSRV**: default normal and build dependencies must support Rust 1.85. Only the opt-in
  sandbox dependency graph may require Rust 1.98 (Wasmtime `=52.0.1`). Check both locks,
  `cargo tree --workspace --locked --offline -e normal,build` and the sandbox tests separately.
  Test and benchmark dependencies can require newer Rust than the default build.
- **Zero required external services**: no database server, no message broker, no cloud. The
  default path is SQLite on local disk; the only network surface is the opt-in loopback proxy
  and the loopback-only server.
- **No implicit downloads**: no model file, no artifact is fetched without an explicit consent
  grant; `AUTOMATIC_DOWNLOADS` stays `false`.

### Optional loopback measurement

Only with an approved local `Qwen3-Embedding-0.6B-4bit-DWQ` endpoint at
`http://127.0.0.1:8082/v1`, run the synthetic 120-record measurement:

```sh
cargo test --locked --offline -p rhizoma-server --test embedding_sidecar \
  measure_repeated_search_latency_loopback -- --ignored --exact --nocapture
```

`RZ_SAMPLE` on stderr identifies the cold search (0) and warm searches (1–5).
`RZ_LOOPBACK_HARNESS: SKIP` means the server was unavailable or a semantic
stage did not run. Only count a successful exit with `RZ_LOOPBACK_HARNESS: MEASURED`.
Cargo's `--offline` controls dependency fetching, not the explicit loopback request.

### Release identity

Keep dated releases newest first using `## [X.Y.Z] - YYYY-MM-DD`. Source archives
without `.git` may rerun the server build script on every build so a later checkout
is detected without `cargo clean`.

## Forbidden heavy dependencies

The `workspace_dag` policy test (`rhizoma-domain/tests/workspace_dag.rs`) enforces the rule
mechanically. `HEAVY_CRATES` is `wasmtime`, `candle`, `onnxruntime`, `tantivy`. A heavy crate
may appear as a direct dependency only at its designated site (currently
`rhizoma-extensions` for `wasmtime`), only as `optional = true`, and only behind a feature that
no `default` feature enables. Adding a heavy crate anywhere else fails the policy test; adding
a new designated site requires an ADR update in the same change.

## Adding a crate

1. Create the member directory with a `Cargo.toml` inheriting `edition.workspace` and
   `rust-version.workspace`, `publish = false`.
2. Declare only dependencies from the workspace table (`[workspace.dependencies]` in the root
   `Cargo.toml`); internal dependencies must respect the DAG in `ARCHITECTURE.md` §1. The
   `workspace_dag` policy test enforces acyclicity of the internal dependency graph, the
   zero-internal-dependency crates (`rhizoma-domain`, `rhizoma-observability`), the
   heavy-crate designated sites, path-dependency resolution to declared workspace members and
   the member/`default-members` correspondence; it does not check a per-crate allowed-edge
   list. The crate-to-crate edge table is documentation in `ARCHITECTURE.md` §1 — record new
   internal edges there when you add them.
3. Add the member to `members` and `default-members` in the root `Cargo.toml`.
4. The crate must not be empty: at least one public type or function plus tests, or the
   workspace policy rejects it.

## Adding a feature

Features are opt-in by default and cost-accounted: record the dependency delta
(`cargo tree` diff), the build-time delta (clean `CARGO_TARGET_DIR`, repeated runs) and the
MSRV impact in the phase record before the feature is considered done. A feature that pulls a
heavy crate follows the rule above.

## Recording benchmarks

A number reaches a decision only with a reproducible run: command, seed, corpus digest, host,
percentiles, artifact path. The policy is `docs/benchmark.md` (local-only material; `docs/` is
git-ignored) — read it before recording anything. Practical rules:

- Criterion benches live in each crate (`[[bench]]` with `harness = false`); run them with
  `cargo bench --offline -p <crate> --bench <name>`.
- Own-scenario numbers are labelled as such; never present them as published-quality results.
- A throttled, aborted or single-run figure is a point estimate: report the spread or mark the
  gap `[pending]`. A `[pending]` marker is honest; a fabricated number is not.
- Benchmarks that touch a remote endpoint follow the pacing and throttle rules of
  `docs/benchmark.md` §1–§3: a `429` ends the run, and a throttled run is never evidence.