# Rhizoma

![Rhizoma](assets/rhizoma-logo-banner.png)

*the root network that remembers* — local-first memory and retrieval for agents: a canonical SQLite store, hybrid retrieval (keyword floor, embeddings, rerank), multi-agent isolation, CRDT-ready sync, a local Studio and an MCP server, in Rust.

Apache 2.0-NC (SPDX `LicenseRef-Apache-2.0-NC`), source-available — see [LICENSE](LICENSE).

## Status: Rust 2.0

The Rust workspace is the shipping implementation (FASE 0–9 of the migration). G10 was executed
2026-12-25 under owner decision; the Python transition state was removed from the repository and
the host, reversible via the retained backup at
`~/.local/share/rhizoma2/legacy-retirement-backup/20261225T121006Z/`. See
`docs/deployment/CUT_OVER.md` and `docs/deployment/CLEANUP.md` (local-only material; `docs/` is
git-ignored).

## The workspace

19 crates under one Cargo workspace (`resolver = "3"`, edition 2024, `rust-version = "1.85"`,
committed `Cargo.lock`). The dependency DAG is enforced by the `workspace_dag` policy test
(`rhizoma-domain/tests/workspace_dag.rs`).

| Crate | Role |
| --- | --- |
| `rhizoma-domain` | ids, `MemoryRecord` and the 8 kinds, bi-temporal types, closed reason vocabulary, config/env resolution chain, compatibility contracts; zero internal dependencies |
| `rhizoma-observability` | tracing/logging facade, redaction by construction, bounded local-only sinks; zero internal dependencies |
| `rhizoma-storage` | canonical SQLite store (single source of truth), `PRAGMA user_version` migration chain, additive sync/multi-agent DDL, backup/restore/compact, import module |
| `rhizoma-temporal` | validity algebra, as-of reconstruction, succession vs contradiction classification |
| `rhizoma-index` | tokenisation, FTS5 derived tables, exact inverted keyword index, rebuild/verify |
| `rhizoma-vector` | exact cosine scan, opt-in IVF sidecar, quantisation, embedding cache |
| `rhizoma-graph` | entity canonicalisation, typed ontology, edge table, adjacency projection |
| `rhizoma-intelligence` | importance/confidence signals, contradiction rules, feedback ledger (neutral by default) |
| `rhizoma-ai` | provider traits and tiers (`Deterministic`, `LoopbackHttp`, `LocalInProcess`, `RemoteHttp`), consent registry, degradation vocabulary |
| `rhizoma-extensions` | extension manifests, deny-by-default capability grants; Wasmtime component sandbox behind the non-default `sandbox` feature |
| `rhizoma-memory` | write path, version append, provenance, scope/permission enforcement, retention |
| `rhizoma-retrieval` | query analysis, strategies, merging, dedup, fusion, tiering, explanation trace |
| `rhizoma-context` | token-budgeted packing, structure-aware compaction, predictive warm-up |
| `rhizoma-sync` | op-log, version-vector merge, conflict records (hand-rolled per-field merge, ADR-017), replica transport |
| `rhizoma-consolidation` | clustering, duplicate fusion, gist promotion, plan journal with `revert`, the bounded Gaia caretaker |
| `rhizoma-planning` | opt-in planning engine: turns Rhizoma memory into a validated planning problem, solves it with a deterministic greedy floor, and records the outcome back; ships inert (`PlanningConfig::default().enabled == false`), is pure (no clock, randomness, I/O or network) and has no MCP/CLI/server surface yet |
| `rhizoma-server` | composition root, service layer, std-only loopback HTTP/1.1 server, Studio bundle, admin gate |
| `rhizoma-mcp` | stdio JSON-RPC MCP server with the frozen tool names and input schemas |
| `rhizoma-cli` | the `rhiz` CLI (legacy alias `jai-ctx`): one JSON document on stdout, exit codes 0/1/2, credentials never printed |

`gpui-memory-view/` (package `rhizoma-view`) is a standalone GPUI consumer outside the workspace:
it renders the `rhizoma-view/1` export document and still accepts the legacy `jai-memory-view/1`
schema id.

## Build and run

```bash
cargo build --release
cargo test --offline
cargo clippy --workspace --all-targets -- -D warnings
cargo run -p rhizoma-cli --bin rhiz -- --help
cargo run -p rhizoma-cli --bin rhiz -- studio    # loopback server + Studio, default 127.0.0.1:8765
cargo run -p rhizoma-mcp                         # stdio MCP server (stdin to stdout)
```

Two notes on the run commands: `rhizoma-cli` builds two bins (`rhiz` and the legacy alias
`jai-ctx`), both thin wrappers over the crate's library transport, so `cargo run` needs
`--bin rhiz`; `rhizoma-server` is a library
crate with no bin target — the server runs through the CLI's `studio` verb.

The CLI verbs: `search`, `context`, `remember` (`--undo`), `migrate`, `migrate-rust`,
`export-view`, `backup`, `restore`, `cache`, `envelope`, `doctor`, `init`, `studio`,
`capabilities`, `agents`, `workspaces`, `shares`, `gaia`. Full list: `rhiz --help`.

## Install

`./install.sh` is the Rust distribution installer (FASE 9): it builds the workspace
(`cargo build --release --offline` against the committed `Cargo.lock`) and installs the `rhiz`
CLI and its legacy alias `jai-ctx` into `~/.local/bin` (override with `--prefix`). Flags:
`--help`, `--dry-run`, `--check`, `--prefix <dir>`, `--no-build`, `--allow-online-fetch`
(one-time cargo-cache population on a connected host) and `--uninstall`. Python-era shims are
backed up into `$XDG_DATA_HOME/rhizoma2/installer-backups/` before being replaced, and
`--uninstall` restores them; the installer never reads, writes or prints settings,
credentials or user memory. G10 was executed 2026-12-25 under owner decision; the Python
transition state was removed from the repository and the host, reversible via the retained
backup. `./install.sh --check` is read-only and post-retirement reports rust=2, conflicts=0.

## Gentle Shell + Engram extension (Rust era)

The opt-in `./install.sh --extensions` (alias `--gentle-shell`) flag syncs the clean Rust-era
`pi/rhizoma/` extension into `~/.pi/agent/extensions/rhizoma` and
`~/.gentle-shell/agent/extensions/rhizoma` atomically and idempotently. It registers the Rust
`rhizoma-mcp` binary as the stdio MCP server under the key `rhizoma` (`mcp__rhizoma__*` for the
six frozen tools, plus the additive multi-agent tools); there is no Python dependency, no Python
shim and no credential in any file.
`./install.sh --check` reports the extension state and `./install.sh --uninstall` removes only
installer-owned extension copies (backing up/restoring foreign files). The sync never overwrites
user settings (`~/.pi/agent/*.json`) or touches skills, Engram or Gaia state. See
`pi/rhizoma/README.md` and `docs/deployment/README.md` (local-only) for the Gentle Shell setup;
`settings.example.json` ships the keyless local preset (`localOnly: true`, embed/rerank on
`http://127.0.0.1:8082/v1`, canonical store `~/.local/share/rhizoma2/store.sqlite3`).

Engram data (`~/.engram/engram.db`) is read-only from the migration pipeline and served through
the canonical store `~/.local/share/rhizoma2/store.sqlite3` (904-row snapshot, `pending=0`);
`rhiz migrate-rust` remains available to absorb later Engram drift. Telemetry is local-only by
architecture: Rust `rhizoma-observability` keeps `export_enabled=false` and `local_only=true`
(redacted local metrics/traces and doctor diagnostics, no external telemetry exporter or network
path).

## Production migration

`rhiz migrate-rust` has run against production (G9): 904 records imported (`transformed: 904`),
`pending=0`, `rejected=0`, 90 cache rows skipped, `verify.clean=true`; a deterministic
re-import on a copy was byte-identical and the backup was restored in rehearsal. The retained
backup is at `~/.local/share/rhizoma2/backups/import-1-75b668d0816bb578`. G10 was executed
2026-12-25 under owner decision; the Python transition state was removed from the repository and
the host, reversible via the retained backup.

## Local inference

The `jai-inference` / omlx proxy on loopback at `http://127.0.0.1:8082/v1` serves embeddings and
rerank keyless: a loopback base URL needs no API key. The opt-in `local-inference` feature of
`rhizoma-ai` formalises that proxy as the local-model tier (`ProviderKind::LocalInProcess`):
consent-gated (a refusal happens before any socket is opened), CPU-first, zero new crates.
Without any model the deterministic floor answers every basic operation; a failing or unconsented
provider degrades to it with a closed reason, never a hard failure. Remote endpoints still
require a key. **Loopback is not authentication**: it restricts reachability to this machine, it
does not authenticate between untrusted local processes or users.

## Opt-in features

| Feature | Crate | Cost |
| --- | --- | --- |
| `local-inference` | `rhizoma-ai` | zero new crates; one module |
| `sandbox` | `rhizoma-extensions` | `wasmtime = "=32.0.0"` (pinned; declared MSRV 1.84.0, inside the workspace 1.85 invariant), optional, never in a default build |

Nothing is downloaded implicitly; no model files are fetched without an explicit consent grant.

## Admin gate

The server binds loopback only (`127.0.0.1`, `localhost`, `::1`; non-loopback hosts are refused
before any socket). Every request must carry a loopback `Host` (and any `Origin` an
`http`/`https` loopback origin), else `403`. Admin mode is opt-in (`rhiz studio --admin`): a
per-session random token printed only to the local console, a closed write-route allowlist, and
`403`/`405` outside it. The default is read-only.

## Offline builds

The committed `Cargo.lock` plus `--offline` is the default path; nothing in this repository
fetches implicitly. An offline machine needs either a pre-populated cargo registry cache or a
vendored directory (`cargo vendor`). The `sandbox` feature's dependency set is not in a default
cache: it needs one `cargo fetch` or a vendored copy before `--offline` works. See
`docs/deployment/README.md` (local-only material).

## Verification observed

Recorded in `docs/benchmark.md` §53 (local-only material; `docs/` is git-ignored):

- `cargo test --offline`: **1312 passed, 0 failed** at HEAD `2c764fb` (commit record; the
  1300 figure in §53 is the earlier FASE 8 baseline).
- Studio/guard/asset contract: **62 tests** (requirement was ≥ 60).
- Export schema compatibility: **3 tests** — `rhizoma-view/1` emitted, legacy
  `jai-memory-view/1` accepted.
- `cargo bench -p rhizoma-server --bench studio_bench --offline` (seed 42, 10 000 records,
  stdlib only): paged list 24.186 ms median, graph 30.413 ms, timeline 27.733 ms; own-scenario,
  single-machine numbers, not a published-quality result.
- `cargo clippy --workspace --all-targets -- -D warnings`: exit 0.

## License

Apache 2.0-NC (SPDX `LicenseRef-Apache-2.0-NC`), source-available — see [LICENSE](LICENSE).
The Python packaging surface (`pyproject.toml`, removed in the G10 retirement of 2026-12-25)
carried the same license identifier.