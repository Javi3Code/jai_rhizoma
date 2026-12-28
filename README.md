# Rhizoma

![Rhizoma](assets/rhizoma-logo-banner.png)

*the root network that remembers* — local-first memory and retrieval for agents: a canonical SQLite store, hybrid retrieval (keyword floor, embeddings, rerank), multi-agent isolation, CRDT-ready sync, a local Studio and an MCP server, in Rust.

Apache 2.0-NC (SPDX `LicenseRef-Apache-2.0-NC`), source-available — see [LICENSE](LICENSE).

## Status: Rust 2.5.0

The Rust workspace is the shipping implementation (FASE 0–9 of the migration). Current release:
2.5.0 (2026-12-27) — [optional pacing for sequential inference jobs](#pacing-sequential-batch-jobs).
See [CHANGELOG.md](CHANGELOG.md). Interactive search and stored memories are unchanged.
G10 was executed 2026-12-25 under owner decision; the Python transition state was removed from
the repository and the host, reversible via the retained backup
at `~/.local/share/rhizoma2/legacy-retirement-backup/20261225T121006Z/`. See
`docs/deployment/CUT_OVER.md` and `docs/deployment/CLEANUP.md` (local-only material; `docs/` is
git-ignored).

## Local Sync and BM25 (since 2.4.0)

BM25 avoids unnecessary document lookups. Sync applies remote batches atomically and
adds author-specific file exchange for trusted local integrations. The host must
identify the sender independently. Before compaction, synchronize all peers or
retain the required author files. See [release notes](CHANGELOG.md#240---2026-12-27).

## 2.3.0: the server hot-path performance wave

- **O(1) repeated-work paths**: `export_view` memoized by the store write counter, the sidecar
  cache tag served from an incremental fingerprint cache, usage-ledger aggregates maintained
  incrementally, O(1) id-to-index lookups in the retrieval engine stages and O(1) layout-cache
  hits in the GPUI viewer; every default output pinned byte-identical.
- **Sidecar follow-ups**: observable `SidecarStats` counters on the status surface, a bounded 30s
  single-flight gate wait (`EMBED_GATE_TIMEOUT`), journal-dirty tracking, and a machine-readable
  `RZ_LOOPBACK_HARNESS` SKIP/MEASURED discriminator on the latency harness.
- **Caretaker working window covers the global scope**: the server seam passes `Scope::Global` to
  the Gaia service; the acting agent stays local for readability checks and trace/audit
  attribution.
- **Accepted loopback sockets restored to blocking mode**: on macOS/BSD the listener's
  `O_NONBLOCK` flag was inherited by accepted sockets, so the read/write timeouts were ignored
  and connections could close with no response; targeted stress (own scenario): 408 passed,
  0 failures over 8 rounds.

## 2.2.0: the embedding sidecar and Gaia visibility

- **ADR-007 embedding sidecar in the live search path** (`rhizoma-server`): the vector crate's
  snapshot + journal sidecar is persisted next to the canonical store, so a repeated identical
  semantic search serves cached corpus vectors with zero embedding computation; invalidation is by
  content fingerprint plus embedding-function identity, and a corrupt or missing sidecar degrades
  to recompute. Hardened after native review: embedding runs outside the state lock behind a
  single-flight gate, journal-only frames survive reopen, `SidecarStats` counters surface
  persistence degradation, and failed writes reclaim their temp file.
- **Gaia block in the `rhizoma-view/1` export**: an additive `gaia` key carries the caretaker
  status report and a bounded 200-action timeline; unconfigured state degrades to
  `available: false` with a reason, and the CLI export resolves Gaia settings. The GPUI viewer
  gains a Gaia panel: a per-run grouped action timeline, counters, audit and quarantine, and an
  honest unconfigured state.
- **Import timestamps**: naive UTC instants from the Engram source parse deterministically instead
  of degrading to epoch 0, and the additive idempotent `repair_record_timestamps` repairs
  epoch-0 records in one transaction (append-only; non-zero timestamps are never overwritten).
- **Verification**: the wave's changes carry native reviews plus independent-verifier probes —
  zero embed calls on repeated identical search, journal survival across reopen, single-flight
  under a blocked slow embed, temp reclaim under failure modes, and wave pins for the
  telemetry, MCP and installer advisories.

## The workspace

19 crates under one Cargo workspace (`resolver = "3"`, edition 2024, `rust-version = "1.85"`,
committed `Cargo.lock`). The dependency DAG is enforced by the `workspace_dag` policy test
(`rhizoma-domain/tests/workspace_dag.rs`).

| Crate | Role |
| --- | --- |
| `rhizoma-domain` | ids, `MemoryRecord` and the 8 kinds, bi-temporal types, closed reason vocabulary, config/env resolution chain (`RHIZOMA_*` > legacy `JAI_CTX_*` > `NAN_*`), compatibility contracts; zero internal dependencies |
| `rhizoma-observability` | tracing/logging facade, redaction by construction, bounded local-only sinks, opt-in usage ledger whose appends are serialized across writers by a sidecar lock so concurrent writers never reuse a `seq`, and whose retention passes serialize under the same lock and refresh the persisted state before rewriting so a concurrent append or rotation is never lost; zero internal dependencies |
| `rhizoma-storage` | canonical SQLite store (single source of truth), `PRAGMA user_version` migration chain, additive sync/multi-agent DDL, backup/restore/compact, import module |
| `rhizoma-temporal` | validity algebra, as-of reconstruction, succession vs contradiction classification |
| `rhizoma-index` | tokenisation, FTS5 derived tables, exact inverted keyword index, rebuild/verify |
| `rhizoma-vector` | exact cosine scan, opt-in IVF sidecar, quantisation, embedding cache |
| `rhizoma-graph` | entity canonicalisation, typed ontology, edge table, adjacency projection |
| `rhizoma-intelligence` | importance/confidence signals, contradiction rules, feedback ledger (neutral by default) |
| `rhizoma-ai` | provider traits and tiers (`Deterministic`, `LoopbackHttp`, `LocalInProcess`, `RemoteHttp`), consent registry, degradation vocabulary |
| `rhizoma-extensions` | extension manifests, deny-by-default capability grants; Wasmtime component sandbox behind the non-default `sandbox` feature |
| `rhizoma-memory` | write path, version append, provenance, scope/permission enforcement, retention |
| `rhizoma-retrieval` | query analysis, strategies, merging, dedup, fusion, tiering, explanation trace, longitudinal evaluation of caller-labelled checkpoints |
| `rhizoma-context` | token-budgeted packing, structure-aware compaction, predictive warm-up |
| `rhizoma-sync` | op-log, version-vector merge, conflict records (hand-rolled per-field merge, ADR-017), replica transport |
| `rhizoma-consolidation` | clustering, duplicate fusion, gist promotion, plan journal with `revert`, the bounded Gaia caretaker |
| `rhizoma-planning` | opt-in planning engine: turns Rhizoma memory into a validated planning problem, solves it with a deterministic greedy floor, and records the outcome back; ships inert (`PlanningConfig::default().enabled == false`), is pure (no clock, randomness, I/O or network) and has no MCP/CLI/server surface yet; the opt-in `preview_plan` previews a caller-authorized pending slice as a deterministic dependency-first order, reporting omissions and degradation without leaking content |
| `rhizoma-server` | composition root, service layer, std-only loopback HTTP/1.1 server, Studio bundle, admin gate, the persisted ADR-007 embedding sidecar |
| `rhizoma-mcp` | stdio JSON-RPC MCP server with the frozen tool names and input schemas; `smart_search` answers an additive per-result retrieval provenance block after the frozen ranked array |
| `rhizoma-cli` | the `rhiz` CLI (legacy alias `jai-ctx`): one JSON document on stdout, exit codes 0/1/2, credentials never printed |

`gpui-memory-view/` (package `rhizoma-view`) is a standalone GPUI consumer outside the workspace:
it renders the `rhizoma-view/1` export document (including the additive `gaia` block), still
accepts the legacy `jai-memory-view/1` schema id, and carries the Gaia panel (per-run action
timeline, counters, audit and quarantine) plus an embeddable telemetry view mounted via
`--ledger`.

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
`capabilities`, `agents`, `workspaces`, `shares`, `gaia`, `usage`. Full list: `rhiz --help`.

## Install

`./install.sh` is the Rust distribution installer (FASE 9): it builds the workspace
(`cargo build --release --offline` against the committed `Cargo.lock`) and installs the `rhiz`
CLI, its legacy alias `jai-ctx` and the `rhizoma-mcp` stdio MCP server into `~/.local/bin`
(override with `--prefix`). Flags: `--help`, `--dry-run`, `--check`, `--prefix <dir>`,
`--no-build`, `--allow-online-fetch` (one-time cargo-cache population on a connected host) and
`--uninstall`. Python-era shims are backed up into `$XDG_DATA_HOME/rhizoma2/installer-backups/`
before being replaced, and `--uninstall` restores them; the installer never reads, writes or
prints settings, credentials or user memory. `./install.sh --check` is read-only and
post-retirement reports rust=2, conflicts=0.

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
`rhiz migrate-rust` remains available to absorb later Engram drift, and `rhiz migrate-rust
--stage drift` reports read-only whether those sources changed since the recorded import
(`matching`, `changed`, `not_imported` or `unknown`). Supply `--from export.json` and a closed
store. An outstanding WAL needs explicit fallback evidence (`--import-report report.json`)
or the check returns `unknown`. Matching fingerprints do not verify individual records.

Telemetry is local-only by
architecture: Rust `rhizoma-observability` keeps `export_enabled=false` and `local_only=true`
(redacted local metrics/traces and doctor diagnostics, no external telemetry exporter or network
path).

## Production migration

`rhiz migrate-rust` has run against production (G9): 904 records imported (`transformed: 904`),
`pending=0`, `rejected=0`, 90 cache rows skipped, `verify.clean=true`; a deterministic
re-import on a copy was byte-identical and the backup was restored in rehearsal. The retained
backup is at `~/.local/share/rhizoma2/backups/import-1-75b668d0816bb578`.

## Local inference

The `jai-inference` / omlx proxy on loopback at `http://127.0.0.1:8082/v1` serves embeddings and
rerank keyless: a loopback base URL needs no API key. The opt-in `local-inference` feature of
`rhizoma-ai` formalises that proxy as the local-model tier (`ProviderKind::LocalInProcess`):
consent-gated (a refusal happens before any socket is opened), CPU-first, zero new crates.
Without any model the deterministic floor answers every basic operation; a failing or unconsented
provider degrades to it with a closed reason, never a hard failure. Remote endpoints still
require a key. **Loopback is not authentication**: it restricts reachability to this machine, it
does not authenticate between untrusted local processes or users.

### Pacing sequential batch jobs

Rust callers can wrap individual provider calls with `rhizoma_ai::pacing::BatchPacer`.
Keep one instance per upstream quota pool. For example, 120 requests/minute spaces
starts at least 500 ms apart; choose a lower share if other clients use the same pool.
`run` returns the required delay without sending anything when it exceeds your local
wait budget. `try_start` never sleeps. `started()` counts admitted calls, including
failures; `waited()` measures local sleep, **not** server queue time or network latency.
`defer_for` accepts a caller-supplied cooldown. Nothing automatically reads proxy
limits or headers. Disable internal retries to account for every HTTP attempt.
This opt-in helper does not change interactive search, merge queries or cache vectors.
See the runnable example in `rhizoma-ai/src/pacing.rs`.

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

Recorded in `docs/benchmark.md` (local-only material; `docs/` is git-ignored):

- 2.5.0: **1,704 workspace tests and 118 headless viewer tests passed**. The optional
  local-inference suite passed 73 tests. Counts exclude ignored measurements.
- Batch pacing: 18,000 simulated starts across six rates respected the configured
  rolling-minute limits. This measures client admission, not server response time.
- In-memory BM25, 10,000 synthetic records: Criterion estimated 29.5% less time for
  the matching query and 98.9% less for a miss versus `586579d`. These are component
  measurements, not end-to-end latency. The comparison covered 3,750 identical rankings
  including score bits, timestamps and IDs.
- Sidecar warm-latency measurement (2.2.0): real loopback 0.6B over 120 records — cold
  58.2/60.8 ms vs warm 3.48–3.73 ms (~16x); a fake provider proves zero new embed calls on warm
  searches. Own scenario, single runs, labelled.
- The 2.2.0 wave's changes carry native reviews plus independent-verifier probes (sidecar
  zero-embed/journal/single-flight/temp-reclaim probes; telemetry, MCP and installer wave pins).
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