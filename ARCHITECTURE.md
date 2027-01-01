# Rhizoma 2.0 — Architecture

This document describes the Rust workspace as it exists at HEAD `2c764fb` on `feat/rhizoma-2`.
Every claim is checkable in the cited file; anything not yet executed is marked `[pending]`.
`docs/` is local-only material (git-ignored); references into it are marked local-only.

## 1. Workspace DAG (19 members)

Root `Cargo.toml`: `resolver = "3"`, `edition = "2024"`, `rust-version = "1.85"`, committed
`Cargo.lock`. `gpui-memory-view` and `fuzz` are excluded from the workspace (standalone
packages). The policy test `rhizoma-domain/tests/workspace_dag.rs` parses every manifest with
a dependency-free TOML reader and enforces acyclicity of the internal dependency graph, the
zero-internal-dependency crates (`rhizoma-domain`, `rhizoma-observability`), the heavy-crate
designated sites, path-dependency resolution to declared workspace members and the
member/`default-members` correspondence; it does not check a per-crate allowed-edge list.
The crate-to-crate edge table below is documentation — record new internal edges there when
you add them.

Internal dependency edges (from each crate's `Cargo.toml`):

| Crate | Internal dependencies |
| --- | --- |
| `rhizoma-domain` | — |
| `rhizoma-observability` | — |
| `rhizoma-storage` | domain, index (shared tokenizer) |
| `rhizoma-temporal` | domain |
| `rhizoma-index` | domain, observability |
| `rhizoma-vector` | domain |
| `rhizoma-graph` | domain, observability, index (shared tokenizer for anchor-link construction) |
| `rhizoma-intelligence` | domain |
| `rhizoma-ai` | domain |
| `rhizoma-extensions` | domain, observability |
| `rhizoma-memory` | domain, observability, storage, temporal, intelligence |
| `rhizoma-retrieval` | domain, observability, temporal, intelligence, index, vector, graph |
| `rhizoma-context` | domain, observability, retrieval, memory, intelligence |
| `rhizoma-sync` | domain, observability, memory, storage |
| `rhizoma-consolidation` | domain, observability, memory, retrieval, intelligence, ai |
| `rhizoma-planning` | domain, intelligence, memory |
| `rhizoma-server` | domain, observability, storage, temporal, index, vector, graph, intelligence, ai, memory, retrieval, context, consolidation |
| `rhizoma-mcp` | domain, observability, server, retrieval, context, memory, storage |
| `rhizoma-cli` | domain, observability, server, storage |

`rhizoma-domain` and `rhizoma-observability` are the two zero-internal-dependency crates
(enforced by the same policy test), so any crate may depend on them without creating a hub
cycle. External dependencies are limited to the workspace table: `serde`, `serde_json`,
`thiserror`, `anyhow`, `tracing`, `rusqlite` (bundled, `modern_sqlite`), `flate2`,
`unicode-segmentation`, plus dev-only `proptest`, `tempfile`, `criterion`.

### Heavy-crate policy

`HEAVY_CRATES` in the policy test is `wasmtime`, `candle`, `onnxruntime`, `tantivy`. A heavy
crate may appear as a direct dependency only at its designated site — `rhizoma-extensions` for
`wasmtime` — only as `optional = true`, and only behind a feature that no `default` feature
enables. Nothing in `HEAVY_CRATES` is compiled by a default build anywhere in the workspace.

## 2. Crate responsibilities

See the table in `README.md` for the one-line roles. The layering rule: transports
(`rhizoma-server`, `rhizoma-mcp`, `rhizoma-cli`) add no logic — they call the service layer of
`rhizoma-server` (`AppState`, `Server`), which composes the engine crates. `rhizoma-ai` is the
only crate permitted to open a network connection (socket-guard test, FASE 4 contract).

## 3. Canonical store: SQLite as single source of truth

`rhizoma-storage/src/schema.rs`: `SCHEMA_VERSION = 1`, `SUPPORTED_SCHEMA_VERSIONS = [1]`,
migrations driven by `PRAGMA user_version` (`MIGRATIONS = [(1, MIGRATION_V1)]`); an unknown
version is refused loudly. The v1 chain creates `meta`, `records`, `record_history`
(append-only bi-temporal history), `oplog`, `conflicts`, `agents`, `workspaces`,
`workspace_members`, `workspace_records`, `shares`, `envelope_audit`, `import_runs`.

The sync and multi-agent tables are **additive**: `ADDITIVE_SYNC_DDL` and
`ADDITIVE_MULTI_AGENT_DDL` run `CREATE TABLE IF NOT EXISTS` on every open without bumping
`PRAGMA user_version`, so no consumer sees a schema-version change. The store applies WAL,
`verify()` on open, and version-gated atomic `backup()`/`restore()`/`compact()`
(`rhizoma-storage/src/store.rs`).

## 4. Derived indexes

All derived artifacts are rebuildable from canonical rows and verified equal after rebuild:

- **Content prefilter** (`rhizoma-storage/src/lexical.rs`): ordinary search and lexical-only
  expanded plans use a disposable SQLite posting table over the exact Rust tokens. Keys are
  non-secret FNV fingerprints, not encryption. A collision adds work, never a scored hit.
  Current rows supply visibility, content and ranking; semantic expansion and tokenless
  requests retain the full eligible stream. Updates replace one record's postings in the
  same transaction. After integrity checks, opening a stale store attempts to finish the
  index before the first lookup. Each transaction tokenizes before taking the write lock
  and commits at most 2,048 rows or 512 KiB of content (one oversized row is allowed).
  This adds startup work but does not hold a single write lock across the entire rebuild.
  On a failed page, search scans the full eligible stream and requests a smaller page
  (64 rows, same byte limit, at most one pending per writer). Closing drains queued work.
  Compatible writes maintain the prefix; a counter gap or generation mismatch restarts it.
  No change to canonical schema version or scoring.
  `rhiz doctor --no-probe` reads `local_store.lexical_index` without starting a rebuild.
  States: `ready`, `stale`, `rebuilding` (with rows scanned) or `unavailable`. The count is
  progress through this pass, not a percentage or an estimate of current store size.
- **FTS5** (`rhizoma-index/src/fts.rs`): derived FTS5 tables in the canonical database,
  `unicode61` tokenizer declared with `tokenchars '_'` so underscore identifiers stay whole;
  `record_id` mapping so writes never orphan rows; generation-stamped layout, migrated once.
- **Exact inverted keyword index** (`rhizoma-index/src/inverted.rs`, `tokenize.rs`): the
  zero-dependency floor; parity with the FTS5 path is pinned (`parity.rs`). BM25 skips
  corpus statistics for misses and reads metadata once per matching document. In-memory
  verification checks update times as well as terms and tags because recency breaks ties.
- **Opt-in IVF sidecar** (`rhizoma-vector/src/ivf.rs`): `IVF_SNAPSHOT_VERSION = 1`,
  deterministic seeded centroids; the default path is the exact cosine scan (`scan.rs`).
  Quantisation and the embedding cache (snapshot + journal) live in the same crate.

## 5. Local inference: provider tiers and consent gate

`rhizoma-ai/src/types.rs`: `ProviderKind` is the closed set `Deterministic`, `LoopbackHttp`,
`LocalInProcess`, `RemoteHttp`. The deterministic floor (hashing embedder, identity reranker)
is behind no feature and always answers — the ADR-013 invariant: an install with no model still
answers every basic operation.

The `local-inference` feature (non-default, zero new crates) adds the `LocalInProcess` tier:
the local loopback proxy (`jai-inference` / omlx at `http://127.0.0.1:8082/v1`) as the
local-model tier, keyless over loopback, CPU-first. The consent gate refuses **before any
socket is opened**; the recorded digest is the identity digest of the proxy `/v1/models` entry;
a wrong digest is `ConsentDigestMismatch`, never "absent". Per-call budgets (default 32 texts /
64 documents) are refused before any socket, never truncated. `embed_or_floor` / `rerank_or_floor`
return the deterministic floor's answer plus the closed `Degradation` instead of an error.
Recorded measurements: `docs/benchmark.md` §51.1 (local-only) — embed p50 36.2 ms, rerank p50
121.0 ms on the measuring host, bit-identical parity with the `LoopbackHttp` tier.

## 6. Wasmtime component sandbox

`rhizoma-extensions`: `ExtensionManifest` parsing with deny-by-default grants (inert manifest →
grant registry), ABI version negotiation, capability intersection/coverage. The `sandbox`
feature (non-default) enables the Wasmtime component model: fuel, epoch deadline, a memory
ceiling per instance, a global call budget, audit vocabulary per decision, and containment of
traps. The optional sandbox pins Wasmtime `=52.0.1` and needs Rust 1.98 or newer.
This replaces the 32.0.0 pin after reported security advisories. Neither the CLI nor MCP
needs this dependency. The default workspace build keeps Rust 1.85; the sandbox is an
explicit exception to that floor, not a feature enabled by default. Keep the root and
fuzz lockfiles synchronized when changing the pin.

Fuel limits do not depend on a timer. Epoch deadlines require an advancing engine.
A host can retain `SandboxHost::start_epoch_ticker(interval)?` across load and run,
or advance epochs externally, never both. The guard stops and joins the worker on
release. The clock applies to every guest on that engine, not to blocking host calls.
No clock, host permissions or extensions are enabled by default.

## 7. CRDT sync: hand-rolled per-field merge (ADR-017)

`rhizoma-sync` implements an op-log with version-vector merge and conflict records. The CRDT
decision (ADR-017, `docs/migration/ARCHITECTURE_DECISIONS.md`, local-only) is a **hand-rolled
per-field merge with zero CRDT crate dependency**, chosen over Yrs 0.28.2 (last-write-wins by
peer seniority discards the losing concurrent value — the constraint "conflict is data" rules
it out) and Automerge 0.6.0 (MSRV/dependency cost). Concurrent writes produce a conflict record
carrying both versions; nothing is silently lost. Merge is commutative, associative and
idempotent (property tests); three-replica convergence holds under every apply order.
For file exchange use `export_authored_json` and `import_oplog_json_from`: the trusted local
host supplies an independently authenticated actor. A mismatch anywhere rejects the whole file,
even for duplicate operations. Do not infer identity from the file or its name. This is not a
signature or a record ownership check. `import_oplog_json` and `apply_remote` are low-level
trusted snapshot/merge APIs; they do not authenticate input (R1-004).

## 8. Multi-agent isolation and the admin gate

Isolation is enforced in the storage query layer (`authorized_predicate` in the `WHERE` clause
plus the `EXISTS` over `shares`) and gated again at the service layer: 3 visibilities ×
5 grant states (`none`, `read`, `write`, `share`, `admin`) × 5 operations (`create`, `read`,
`update`, `delete`, `share`) = **75 cells** at each layer, pinned by tests in
`rhizoma-storage`, `rhizoma-server`, `rhizoma-mcp`, `rhizoma-cli` and `rhizoma-domain`
(`docs/security/multi-agent.md`, local-only). `workspace_members` / `workspace_records` are
bookkeeping, never a read grant.

The HTTP surface (`rhizoma-server/src/{http,guard,config}.rs`): binds loopback only (closed
host list, validated before any socket); every request must carry a loopback `Host` and any
`Origin` an `http`/`https` loopback origin (DNS-rebinding defence), else `403`; admin mode is
opt-in with a per-session random token printed only to the local console, a constant-time
token comparison, and a closed write-route allowlist (`ADMIN_MUTATION_ROUTES`,
`MULTI_AGENT_WRITE_ROUTES`); writes outside it are `403`, non-allowlisted methods `405`.
Default port `8765` (`DEFAULT_PORT`).

## 9. Observability: redaction by construction

`rhizoma-observability` (`docs/architecture/observability.md`, local-only): `Event::new`
redacts the message and every field value before the event exists, `Deserialize` redacts again,
and `ObserverHandle::record` sanitizes once more before writing to a sink. The deterministic
policy (no regex dependency, no wall clock) redacts sensitive field names (`token`, `secret`,
`password`, `api_key`, `authorization`), bearer tokens, `sk-`/`ghp_`/`AKIA` provider keys,
env-style secret pairs and secret-shaped blobs. Sinks are bounded and local-only:
`InMemorySink` (ring buffer, default capacity 256), `TracingSink`, `NoopSink`. Invariants
enforced at construction: `local_only` must be `true`; `export_enabled` must be `false` —
there is no telemetry exporter.

## 10. `rhizoma-view`: the GPUI consumer

`gpui-memory-view/` (package `rhizoma-view`, standalone, never adopts a parent workspace) is a
read-only GPUI memory-graph view: native canvas painting, no webview, no network at runtime.
It consumes the `rhizoma-view/1` export document emitted by the server's export route and the
CLI's `export-view` verb; the top-level `schema` key must carry `rhizoma-view/1` (canonical) or
the legacy `jai-memory-view/1` — pre-rebrand exports keep loading; any other id is rejected.
The `live` feature adds the demo's `--url` loader against `GET /api/export/view`.

### Interactive embedding waits

Settings-based loopback embeddings default to a 30-second network budget per call, shared by connect, partial writes and reads, retries and backoff. `RHIZOMA_TIMEOUT` (then `JAI_CTX_TIMEOUT`, `NAN_TIMEOUT`) overrides it; injected configurations retain their supplied timeout. A short timeout such as four seconds is opt-in: it can discard a valid slow response and return lexical-only hits. Reranking retains its separate per-operation timeout. Each cache gate waits up to half the embedding budget, capped at two seconds even for long explicit timeouts, before reporting an embedding failure. The lexical fallback remains available. These are separate bounds, not an end-to-end search SLA: document and query calls, local work and reranking can add up.

## 11. Known gaps (honest list)

- **Sync**: a delta cannot restore operations already pruned on the sender (R3-003).
  Before **each** checkpoint or compaction, synchronize every peer or preserve the
  required `export_authored_json` files from each author in trusted local storage.
  Check that the configured actor is correct and that the archive covers the missing
  counters: relayed stamps are excluded and a different actor can yield an empty file.
  Replay retained files in counter order with `import_oplog_json_from` and an
  independently authenticated author. An empty export is a no-op, not evidence
  of convergence. Without retained history, a local checkpoint restores only the
  same replica; it is not a peer snapshot-transfer protocol.
  Remote batches stage a copy of the state and retained log, then commit rows and conflict
  projections in one SQLite transaction before publishing the copy (R1-003 / R3-002).
  This costs memory proportional to replica size. The global admission limit is 1,024 entries
  above gaps (R1-002); deliver missing counters before retrying a refused batch. It is not a
  byte limit or a retention limit on stamp history. Existing durable logs replay without it.
- **Measurement limits**: bounded local fuzz campaigns ran without ASan. Loopback HTTP
  timings exclude browser paint. The retrieval corpus is project-owned, not an external
  quality benchmark. Evidence and methodology: `docs/benchmark.md` (local only).
- **Integration gaps**: the production host must choose an epoch driver and cadence;
  `Search`/`ProvideConnector` host functions fail closed; the CLI does not use `GET /api/doctor`.
- **Anchor-link knob unconsumed**: `RHIZOMA_ANCHOR_LINKS` resolves through the config chain,
  but no composition path reads it yet: `Store` exposes no accessor for its private writer
  connection and no crate composes graph anchor links, so the derived anchor-link layer stays
  invocation-only and the knob changes no behaviour until a public serialized-writer job seam
  on `Store` or an owning graph-maintenance path in the composition layer lands
  (advisory R3-anchor-knob-unconsumed; the non-effect is pinned by
  `rhizoma-graph/tests/anchor_links.rs`).
- **MSRV**: Rust 1.85 is the declared default build floor, not a tested CI matrix.
  The current development dependencies include Criterion (1.86) and proptest (1.88).
  Use Rust 1.98 or newer for `--features sandbox` or `--all-features`.
- **Duplicate-build-target manifest warning — resolved**: the transport now lives in
  `rhizoma-cli/src/lib.rs` (`rhizoma_cli::run`); the `rhiz` and `jai-ctx` bins are thin wrappers
  (`src/main.rs` and `src/bin/jai_ctx.rs`), so cargo no longer warns about the duplicate build
  target (`docs/benchmark.md` §52.5, local-only); `default-run = "rhiz"` is set in
  `rhizoma-cli/Cargo.toml` to pin the default.

### Resolved since the previous revision

- **ADR-017 Status is no longer stale**: it now reads `Aceptado / Verificado`
  (`docs/migration/ARCHITECTURE_DECISIONS.md`, ADR-017 Status line, local-only); the
  hand-rolled per-field merge it records is implemented in `rhizoma-sync`.
- **The flaky Gaia lock test is fixed**: `concurrent_acquires_cannot_both_win_the_lock`
  (`rhizoma-consolidation/tests/gaia.rs`) was repaired in commit `1d4e88a` via atomic staged
  hard-link publication and claim-serialized stale reclamation; 30/30 focused runs and three
  full-suite green runs were recorded for the fix. The native review of the fix was escalated
  with two unknown-causality findings (R1-001, R4-001), both downgraded to non-causal
  (`unverified_location`) and informational under the frozen review policy.
- **Production migration and Rust installer exist**: `rhiz migrate-rust` ran against production
  (904 records, `pending=0`, `rejected=0`, 90 cache rows skipped, `verify.clean=true`;
  deterministic re-import byte-identical; backup restored in rehearsal; retained backup at
  `~/.local/share/rhizoma2/backups/import-1-75b668d0816bb578`), and `./install.sh` is now the
  Rust distribution installer (contract in `README.md`). The Python cut-over was completed on 2026-12-25.
