# Changelog

**Rhizoma** — *the root network that remembers*

A local-first memory retrieval package with zero runtime dependencies.

## Contents

| Release | Date | In one line |
| --- | --- | --- |
| [Unreleased](#unreleased) | — | The audit-v020 wave: Gaia validation, standalone alignment, Studio admin, performance instruments |
| [0.2.0](#020---2026-12-20) | 2026-12-20 | The Gaia caretaker release |
| [0.1.0](#010---2026-12-20) | 2026-12-20 | The initial public release |

*Format: [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) · [Semantic Versioning](https://semver.org/spec/v2.0.0.html).*

---

## [Unreleased]

The audit-v020 wave: Gaia validation, standalone alignment, Studio admin, and
performance instruments.

> **Highlight** — the wave closes with two reproducible instruments: a Gaia
> maintenance validation check and a local-first performance bench.

### ✨ Added

- **Standalone LocalStore mode, aligned everywhere** — the `rhiz` CLI, the Pi
  extension settings, and the MCP server now resolve the same local store path,
  so the Engram-free mode behaves uniformly across every surface.
- **`rhiz studio --admin`** — an opt-in admin control center for the Studio web
  UI, guarded by a one-time token that is never stored and never re-served.

### 🐛 Fixed

- **`rhiz doctor` local-only guard is environment-only** — an explicit
  environment value beats the settings chain; the settings preset is reported
  informatively instead of being enforced.
- **Studio admin mode refuses a pathless caretaker store** — no silent fallback
  to a default location.

### 📚 Docs

- **Agent-skills install truth unified** across the README and the installer.
- **README coverage extended** — Studio admin mode, the CLI standalone path, and
  the audit-v020 bench instruments.
- **Real local-semantic measurements recorded** for the local performance bench,
  including the 10k hybrid measurement with explicit remote NaN rerank.
- **Test suite count re-baselined** to 3336 after the audit-v020 merge.

### ✅ Tests

- **Gaia loss exit code and full-horizon ground truth pinned** in the bench
  suite.

### 📊 Benchmarks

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

### ✨ Added

- **Gaia, the symbolic memory caretaker (G1 + G2)** — an opt-in core engine that
  tends memory over time, shipped with the `rhiz gaia` CLI (`run`, `restore`,
  `status`, `trace`, `cron`, `provision`) and a settings config family.
- **Engram-free standalone mode is now first-class** — a documented, tested
  modality in which Rhizoma runs entirely on a local store, with no Engram
  dependency.
- **Studio read-only readouts** — agent network and system readouts with honest
  limits disclosure.

### 🔧 Changed

- **Version bumped to 0.2.0** for this release.

### 🐛 Fixed

- **Local-first guard shipped in the settings preset** — with the capability
  switches mapped.
- **Stale MIT claim corrected** in the Neo4j port, and license consistency
  pinned across the repository.
- **Gaia G1 verification advisories closed** with durable regression pins.

### 📚 Docs

- **GitHub install one-liner added** to the README.
- **Repository rename propagated** — Rhizoma references updated to the renamed
  `jai_rhizoma` repository.

### ✅ Tests

- **8 post-E14 `scope_matches` survivors killed** in the candidate store.
- **Four durable regression tests pinned** from the standalone verification.
- **405 write refusal pinned** on every Studio route.
- **Inertness pins exempted** for the opt-in Gaia and Studio surfaces, with the
  suite baseline refreshed.

---

## [0.1.0] - 2026-12-20

The initial public release: the whole stack in one foundation.

> **Highlight** — the full stack ships at once with zero runtime dependencies.

### ✨ Added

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

### 🔧 Changed

- **Retrieval hot path amortized** (E14/S24) for lower per-call overhead.
- **License settled on Apache 2.0-NC** (`LicenseRef-Apache-2.0-NC`) after an
  interim MITNC-1.0 step — source-available, not OSI open source.

### 🐛 Fixed

- **Bearer-token redaction** — the MCP guardrail credential rule now redacts the
  whole token (R1-001).

### 📚 Docs

- **Tracked markdown rewritten for external readers** — tables and short lists
  over prose, verified links, and measured numbers kept only where they are the
  evidence.
- **New guide material** — a five-minute quick start and switch table, product
  identity and positioning, and the local-only Engram-independence guide.

### ✅ Tests

- **Suite pinned through the release wave** — the observed baseline growing from
  3016 to 3069 tests.
- **Agent-simulation instrument and standalone local-store lifecycle pinned**
  end-to-end.

### 📊 Benchmarks

- **Product-evolution pipeline-arm loss decomposition diagnosis.**
- **Agent-simulation evaluation instrument.**
- **Efficiency bench script.**
