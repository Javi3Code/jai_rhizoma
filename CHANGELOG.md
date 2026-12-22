# Changelog

**Rhizoma** — *the root network that remembers*

A local-first memory retrieval package with zero runtime dependencies.

## Contents

| Release | Date | In one line |
| --- | --- | --- |
| [0.5.0](#050---2026-12-23) | 2026-12-23 | The memory-migration wave: the deterministic migration layer, `rhiz migrate`, the migration skill, the score-only candidate pool and single-transaction migration writes |
| [0.4.0](#040---2026-12-22) | 2026-12-22 | The perf-040 optimization wave: hot-path norms, opt-in binary cache and int8/zlib storage, `#tag` facets, opt-in IVF ANN |
| [0.3.0](#030---2026-12-21) | 2026-12-21 | The agent-facing write path (`rhiz remember`, `--undo`, `search --batch`) and the audit-v020 instruments |
| [0.2.0](#020---2026-12-20) | 2026-12-20 | The Gaia caretaker release |
| [0.1.0](#010---2026-12-20) | 2026-12-20 | The initial public release |

*Format: [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) · [Semantic Versioning](https://semver.org/spec/v2.0.0.html).*

---

## [0.5.0] - 2026-12-23

The memory-migration wave: memories from other systems migrate into Rhizoma
through a deterministic, stdlib-only adapter layer, plus the optimizations that
make migrating large exports performant — every default path stays
byte-identical.

> **Highlight** — `rhiz migrate` ingests an external memory export (plain JSON,
> Markdown notes or generic memory JSON) through the deterministic adapter
> layer and lands it in a version-1 store through the validated remember path:
> secret-filtered, undo-journaled, and batched into a single transaction.

### Added

- **Deterministic migration adapter layer** (`src/memory_migration.py`) — maps
  external record shapes (plain JSON / Markdown notes / generic memory JSON) to
  canonical `Observation`/LocalStore rows; collapses near-duplicates through
  `dedup.find_duplicates` and invalidates — never deletes — superseded records;
  stdlib-only, no I/O.
- **`rhiz migrate` — the migration verb** — reads an external export file,
  applies the adapter layer and writes through the existing remember
  validation/secret-filter/undo-journal path into a version-1 store; the import
  manifest is registered as a versioned sidecar kind (`src/memory_backup.py`).
- **memory-standard-migration skill** — the local-only workflow skill (git-
  ignored, pinned in the canonical-skills test) that understands an external
  memory standard and adapts its extraction to injection.
- **`LocalStore.write_batch`** — additive batch-write primitive: many rows in a
  single commit; `write` delegates to it and the per-record journal semantics
  are unchanged.
- **Score-only candidate pool pass with bounded top-k selection** — the shared
  candidate-build pool no longer enumerates every row per query; measured
  ~6.9x faster on a 20k-row pool with byte-identical output, pinned by
  differential tests.

### Changed

- **Migration writes batched into one transaction** — `rhiz migrate` collects
  the adapted payloads and lands a large export in a single `write_batch`
  commit (a 200-record export lands in exactly 1 commit); the secret pre-scan,
  undo journal, manifest and summary are untouched.

---

## [0.4.0] - 2026-12-22

The perf-040 optimization wave: the retrieval hot path gets faster and the
store smaller behind opt-in flags, with every default path byte-identical.

> **Highlight** — opt-in storage and retrieval upgrades land together: a binary
> embedding cache, int8/zlib LocalStore storage with schema v2, and an IVF ANN
> index with measured parity — while every default path stays byte-identical.

### Added

- **Hoisted norms in the pairwise cosine hot path** — the query norm is computed
  once per query and each document norm once per pool, so the per-pair work is a
  dot product plus one division; scores are byte-identical, pinned by
  differential tests.
- **Opt-in binary embedding cache** — `RHIZOMA_EMBEDDING_BINARY=1` writes
  embeddings as a packed binary snapshot instead of JSON; the reader sniffs the
  format, so legacy and binary caches read in both directions with no forced
  migration.
- **Opt-in int8 quantization and zlib content compression for LocalStore** —
  per-vector int8 scale and compressed content shrink the store; either flag
  stamps schema version 2, a version-1 store migrates in place, and the default
  stays version 1 with byte-identical rows.
- **Version-2 stores accepted and decoded across surfaces** — the Studio and CLI
  gates accept any supported schema version, and Studio serves decoded content
  and dequantized vectors.
- **Deterministic `#tag` facets filter** — a query carrying `#tag` tokens
  restricts the scan and ranking to the tagged subset before every ranking
  stage, via a derived facet table and an in-memory inverted index; tag-free
  queries are byte-identical.
- **Tags carried through the MCP candidate store** — `#tag` queries through the
  MCP tool surface now return the tagged subset instead of the empty subset.
- **Opt-in pure-Python IVF ANN index** — behind `RHIZOMA_ANN` (default off),
  with measured parity: at 16k memories, nprobe=8 gives 16.77x p50 latency at
  recall 1.0000, with the build cost disclosed.

### Changed

- **CLI and MCP tag canonicalization unified** — the CLI now maps observation
  tags through the same canonical slug normalizer as MCP, so both transports
  carry canonical slugs; output stays byte-identical.

### Fixed

- **Wiki-value verdict determinism** — the verdict string no longer embeds the
  hop's p50 latency, so same-seed runs produce identical verdicts; accuracy
  numbers unchanged.

### Benchmarks

- **Wiki/graph layer value measured** — on a link-required scenario, one-hop
  wikilink expansion recovers old information (1.000 vs 0.000 baseline) with no
  regression on current retrieval; caveats recorded (own-scenario, keyword-path,
  no intent awareness). Adoption remains a user decision.

### Docs

- **README wording contracts restored** — the installer-skills clause and the
  Spanish "Fuente única de verdad" section, both pinned by tests, restored
  verbatim.

---

## [0.3.0] - 2026-12-21

The agent-facing write-path release: the audit-v020 instruments — Gaia
validation, standalone alignment, Studio admin, performance benches — and the
first `rhiz` CLI write path — `rhiz remember`, `rhiz search --batch`,
`LocalStore.delete`, and `rhiz remember --undo`.

> **Highlight** — the `rhiz` CLI gains its first write path: `rhiz remember`
> writes a validated, secret-filtered memory offline, and `rhiz remember --undo`
> reverses the most recent journaled write — agent writes are now reversible.

### Added

- **`rhiz remember` — the agent-facing write** — the first write path in the
  `rhiz` CLI: a validated, offline memory write for unattended agents, secret-
  filtered before the write and journaled for reversibility.
- **`rhiz search --batch` — the JSONL batch read** — one process for many
  queries: JSON requests on stdin, JSONL results on stdout in input order, with
  per-line error isolation and `--top-k`/`--scope` as batch-wide defaults.
- **`LocalStore.delete` — the per-key delete primitive** — physical per-key
  deletion in the local store; by owner decision, Gaia's purge now physically
  deletes LocalStore rows instead of marking them archived.
- **`rhiz remember --undo` — reversible writes** — undoes the most recent
  journaled write: an update writes the journaled prior row back, a new key is
  deleted via `LocalStore.delete`; the undo is itself journaled, so it is
  reversible too.
- **Standalone LocalStore mode, aligned everywhere** — the `rhiz` CLI, the Pi
  extension settings, and the MCP server now resolve the same local store path,
  so the Engram-free mode behaves uniformly across every surface.
- **`rhiz studio --admin`** — an opt-in admin control center for the Studio web
  UI, guarded by a one-time token that is never stored and never re-served.

### Fixed

- **`rhiz doctor` local-only guard is environment-only** — an explicit
  environment value beats the settings chain; the settings preset is reported
  informatively instead of being enforced.
- **Studio admin mode refuses a pathless caretaker store** — no silent fallback
  to a default location.

### Docs

- **Agent-skills install truth unified** across the README and the installer.
- **README coverage extended** — Studio admin mode, the CLI standalone path, and
  the audit-v020 bench instruments.
- **README documents the write path** — `rhiz remember` (secret filter, undo
  journal, env defaults), `rhiz search --batch`, and `rhiz remember --undo`.
- **Real local-semantic measurements recorded** for the local performance bench,
  including the 10k hybrid measurement with explicit remote NaN rerank.
- **Test suite count re-baselined** — 3336 after the audit-v020 merge, then
  3406 and 3431 as the write-path wave added 95 tests.
- **Changelog introduced** — versioned release entries up to v0.2.0 with plain
  Keep a Changelog group headers.
- **README trimmed** — removed the duplicated capabilities cross-reference.

### Tests

- **Gaia loss exit code and full-horizon ground truth pinned** in the bench
  suite.
- **Gaia purge re-pinned to physical deletion** — the four tests that pinned the
  mark-archived fallback now assert rows are physically absent, with the deleted
  flags and the restore round-trip.

### Benchmarks

- **Reproducible Gaia maintenance validation instrument**
  (`bench/gaia_eval.py`) — a deterministic check of the caretaker's maintenance
  behavior, with the loss exit code and full-horizon ground truth pinned.
- **Local-first performance bench** (`bench/local_perf_bench.py`) — measures the
  local retrieval path with a real semantic endpoint arm.
- **Opt-in remote NaN rerank** — `--allow-remote-rerank` (default off) enables
  the metered NaN rerank endpoint, with the hybrid configuration disclosed in
  the output.
- **Gaia state cap scaled** for the bench-isolated run so the 100k-memory run
  completes.

---

## [0.2.0] - 2026-12-20

The Gaia caretaker release.

> **Highlight** — Gaia, the symbolic memory caretaker, arrives as an opt-in core
> engine with its own `rhiz gaia` CLI.

### Added

- **Gaia, the symbolic memory caretaker (G1 + G2)** — an opt-in core engine that
  tends memory over time, shipped with the `rhiz gaia` CLI (`run`, `restore`,
  `status`, `trace`, `cron`, `provision`) and a settings config family.
- **Engram-free standalone mode is now first-class** — a documented, tested
  modality in which Rhizoma runs entirely on a local store, with no Engram
  dependency.
- **Studio read-only readouts** — agent network and system readouts with honest
  limits disclosure.

### Changed

- **Version bumped to 0.2.0** for this release.

### Fixed

- **Local-first guard shipped in the settings preset** — with the capability
  switches mapped.
- **Stale MIT claim corrected** in the Neo4j port, and license consistency
  pinned across the repository.
- **Gaia G1 verification advisories closed** with durable regression pins.

### Docs

- **GitHub install one-liner added** to the README.
- **Repository rename propagated** — Rhizoma references updated to the renamed
  `jai_rhizoma` repository.

### Tests

- **8 post-E14 `scope_matches` survivors killed** in the candidate store.
- **Four durable regression tests pinned** from the standalone verification.
- **405 write refusal pinned** on every Studio route.
- **Inertness pins exempted** for the opt-in Gaia and Studio surfaces, with the
  suite baseline refreshed.

---

## [0.1.0] - 2026-12-20

The initial public release: the whole stack in one foundation.

> **Highlight** — the full stack ships at once with zero runtime dependencies.

### Added

- **Initial public release of Rhizoma** — the retrieval core, the MCP server, the
  Pi extension, the `rhiz` CLI, the `rhiz studio` local web UI, a self-contained
  static HTML memory export view, and a local suite profile with owned CLI
  launchers.
- **Zero runtime dependencies** across the whole stack.
- **Renamed stack with legacy shims kept** — the Rhizoma-named surfaces ship
  head-first, while the legacy `jai-ctx` CLI alias and the previous MCP module
  name stay wired so existing installs keep working.
- **Semantic candidate expansion** — opt-in, with paired evaluation.
- **Dynamic-chunk parallel scoring** — behind an environment switch.
- **Per-scope tool capabilities** — published as a machine envelope and wired
  across MCP, CLI, and settings.
- **Local MemoryPort persistence** — opt-in, with maintenance surfaces.
- **LocalStore restore** — version-gated atomic replacement, plus `--local-only`
  on `rhiz init`.
- **Structure-aware context compaction** — with provenance.
- **Memory placement planner** — deterministic, plus an optional model-backed
  planner with validation, fallback, and declared subsumption.
- **MCP safety** — an opt-in stdlib output guardrail for the MCP surface.

### Changed

- **Retrieval hot path amortized** (E14/S24) for lower per-call overhead.
- **License settled on Apache 2.0-NC** (`LicenseRef-Apache-2.0-NC`) after an
  interim MITNC-1.0 step — source-available, not OSI open source.

### Fixed

- **Bearer-token redaction** — the MCP guardrail credential rule now redacts the
  whole token (R1-001).

### Docs

- **Tracked markdown rewritten for external readers** — tables and short lists
  over prose, verified links, and measured numbers kept only where they are the
  evidence.
- **New guide material** — a five-minute quick start and switch table, product
  identity and positioning, and the local-only Engram-independence guide.

### Tests

- **Suite pinned through the release wave** — the observed baseline growing from
  3016 to 3069 tests.
- **Agent-simulation instrument and standalone local-store lifecycle pinned**
  end-to-end.

### Benchmarks

- **Product-evolution pipeline-arm loss decomposition diagnosis.**
- **Agent-simulation evaluation instrument.**
- **Efficiency bench script.**
