# Changelog

**Rhizoma** — *the root network that remembers*

A local-first memory retrieval package with zero runtime dependencies.

## Contents

| Release | Date | In one line |
| --- | --- | --- |
| [Unreleased](#unreleased) | — | No pending changes |
| [2.7.0](#270---2027-01-01) | 2027-01-01 | Drift-scored consolidation plans, an opt-in adaptive filtering stage behind search and an opt-in anchor-link construction mode |
| [2.6.1](#261---2026-12-31) | 2026-12-31 | Exact rerank selection, build identity and semantic measurement checks |
| [2.6.0](#260---2026-12-31) | 2026-12-31 | Scoped search, import drift, build attribution and sandbox upgrade |
| [2.5.0](#250---2026-12-27) | 2026-12-27 | Optional pacing and wait budgets for sequential inference jobs |
| [2.4.0](#240---2026-12-27) | 2026-12-27 | Atomic local Sync batches, host-bound file exchange and faster in-memory BM25 searches |
| [2.3.0](#230---2026-12-27) | 2026-12-27 | The server hot-path performance wave: `export_view` memoized by the store write counter, an incremental sidecar fingerprint cache, O(1) usage-ledger aggregates, O(1) retrieval id lookups and viewer layout/cluster caches, the sidecar follow-ups (observable stats, bounded gate, journal-dirty), the caretaker working window covers the global scope, and accepted loopback sockets restored to blocking mode |
| [2.2.0](#220---2026-12-27) | 2026-12-27 | The embedding-sidecar and Gaia-visibility release: the persisted ADR-007 embedding sidecar makes repeated identical semantic searches ~16x faster warm (own-scenario measurement), the GPUI viewer gains a Gaia panel with real-time layouts, and the usage-telemetry, MCP and installer waves close their advisory findings |
| [2.1.0](#210---2026-12-25) | 2026-12-25 | The headless store bridge for `rhiz export-view` (`--store` reads the LocalStore's rows read-only through the additive `export_store_rows()` seam), the usage-telemetry wave — the opt-in durable usage ledger, `rhiz usage`, the product-health panel and the settings-gated semantic-provider composition on the read path — plus the bridge hardening (bounded connect/read timeouts, a 64 MiB body cap, `--url` with `--fixture` a usage error) |
| [2.0.0](#200---2026-12-25) | 2026-12-25 | 19-crate Rust workspace, migration pipeline and offline installer |
| [0.10.0](#0100---2026-12-24) | 2026-12-24 | Studio diagnostics, paging and graph export |
| [0.9.0](#090---2026-12-24) | 2026-12-24 | The package-architecture wave: `src/` becomes the `rhizoma` package with faithful re-export shims and a lazy facade, plus the comment-quality pass, the loopback-security note and the preset capability switches |
| [0.8.0](#080---2026-12-23) | 2026-12-23 | The local-inference wave: keyless loopback embeddings and rerank (`NaNProvider` sends no `Authorization` header when the base URL is loopback and no key is set, a remote endpoint still requires one) and the complete keyless Jai inference preset pinned in the shipped settings example |
| [0.7.0](#070---2026-12-23) | 2026-12-23 | The consolidation-and-optimization release: conditional undo with a drift guard, recoverable migrations, atomic store creation and the ANN immutability contract, plus opt-in parallel embedding fan-out, rerank cache journaling and the persisted IVF ANN sidecar — defaults byte-identical, ANN stays opt-in |
| [0.6.7](#067---2026-12-22) | 2026-12-22 | The identity wave: the three agent skills are confirmed local-only (sync-tool installed, deliberately untracked), the README-pinning tests are realigned, and the banner becomes a mycelium-identity SVG (static + animated) |
| [0.6.6](#066---2026-12-22) | 2026-12-22 | The S6 wave: the Engram bound knob reaches the settings bridge, the ANN pool fingerprint drops to O(N) (21x measured), and the README is synthesized from 413 lines to 54 |
| [0.6.5](#065---2026-12-22) | 2026-12-22 | The Big-O perf wave: heapq partial selection instead of full sorts, direct keyword-index postings walks, and O(h·T) token-set scoring in the opt-in Engram bound — default paths byte-identical |
| [0.6.4](#064---2026-12-22) | 2026-12-22 | The natural-corpus validation: the Engram bound's decline gate is now O(1), full-set equality 79/79 stable, whole-token queries stay ~31.9x faster |
| [0.6.3](#063---2026-12-22) | 2026-12-22 | The external-audit response: the Engram bound made substring-safe and WAL-aware (p50 24.74x), and the suite baseline unified to 3656/273 |
| [0.6.2](#062---2026-12-22) | 2026-12-22 | The S3 follow-up wave: facade `RHIZOMA_KEYWORD_INDEX` parity, test hygiene, and the opt-in EngramSource indexed bound (p50 33.1x at N=20000, byte-identical default) |
| [0.6.1](#061---2026-12-22) | 2026-12-22 | The keyword-index opt-in reaches the shipped transports — `RHIZOMA_KEYWORD_INDEX` / `keywordIndex` through MCP and settings — plus the review's advisory docs cleanups |
| [0.6.0](#060---2026-12-22) | 2026-12-22 | The ontological-perf wave: the opt-in KeywordIndex candidate bound (44–95x measured), hoisted norms in `find_related`/`_expand_candidate_pool`, `EmbeddingStore.prewarm` and a process-level MCP retriever cache |
| [0.5.0](#050---2026-12-22) | 2026-12-22 | The memory-migration wave: the deterministic migration layer, `rhiz migrate`, the migration skill, the score-only candidate pool and single-transaction migration writes |
| [0.4.0](#040---2026-12-22) | 2026-12-22 | The perf-040 optimization wave: hot-path norms, opt-in binary cache and int8/zlib storage, `#tag` facets, opt-in IVF ANN |
| [0.3.0](#030---2026-12-21) | 2026-12-21 | The agent-facing write path (`rhiz remember`, `--undo`, `search --batch`) and the audit-v020 instruments |
| [0.2.0](#020---2026-12-20) | 2026-12-20 | The Gaia caretaker release |
| [0.1.0](#010---2026-12-20) | 2026-12-20 | The initial public release |

*Format: [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) · [Semantic Versioning](https://semver.org/spec/v2.0.0.html).*

---

## Unreleased

No pending changes.

---

## [2.7.0] - 2027-01-01

The absorption-promotion wave: three research increments land additive and default-off —
a drift metric on consolidation plans, an adaptive filtering stage behind search and an
anchor-link construction mode over the canonical store.

> **Highlight** — `RHIZOMA_ADAPTIVE_FILTER=1` puts an adaptive threshold and dedup stage
> behind search; every default path stays byte-identical.

### Added

- **Drift-scored consolidation plans** — `rhizoma-consolidation` exposes `score_plan_drift`
  and `DriftReport`, a Structural-Fidelity-style drift metric over consolidation clusters.
  Reporting-only: plan behavior and outputs are unchanged.
- **Adaptive filtering behind search** — `rhizoma-retrieval`'s opt-in stage thresholds
  candidates with `tau(q)=max(tau_min, mu_s - alpha*sigma_s)` and reuses the audited dedup
  rule. Knob `RHIZOMA_ADAPTIVE_FILTER` / settings `adaptiveFilter`, default off; the default
  path is byte-identical. When enabled, server search and the `context --max-tokens` path
  run the stage, and invalid parameters (`InvalidTauMin`/`InvalidAlpha`) are named in the
  degraded note.
- **Anchor-link construction mode** — `rhizoma-graph`'s opt-in `anchor_links` module links
  records through shared anchors with derived tables `anchor_link_meta/postings/edges`,
  incremental `link_record`, `rebuild_anchor_links` and `verify_anchor_links`; no LLM calls,
  fan-out bounded to 64 participants per anchor. Knob `RHIZOMA_ANCHOR_LINKS` / settings
  `anchorLinks`, default off; the knob resolves but is inert until a composition layer wires
  it (ARCHITECTURE.md §11).

### Docs

- **Architecture edge and known gap** — the graph→index edge (shared tokenizer for
  anchor-link construction) is recorded in ARCHITECTURE.md §1; §11 records the anchor-link
  knob's inert-until-wiring state.

---

## [2.6.1] - 2026-12-31

Large searches do less sorting, and diagnostics distinguish releases and semantic runs more reliably.

> **Highlight** — When a reranker needs only a small fraction of a large pool, Rhizoma
> selects that prefix without changing the order of tied candidates.

### Changed

- **Rerank selection** — Use partial selection for pools of at least 128 candidates
  when the requested window is at most one quarter of the pool. Preserve the full-sort order.

### Fixed

- **Build identity** — Ignore numbered unreleased headings and invalid calendar dates.
  Refresh the revision after Git initialization and reftable changes, including linked worktrees.
- **Semantic measurements** — Exclude lexical fallback from cold and warm latency samples.
  Progress events identify the sample in flight without logging query or record content.

---

## [2.6.0] - 2026-12-31

Search can now filter scope before ranking, and usage reports distinguish builds.

> **Highlight** — `rhiz version` identifies the build behind a usage epoch. Older
> `0.1.0` epochs remain unchanged and may contain more than one build.

### Added

- **Sandbox clock** — `SandboxHost::start_epoch_ticker` optionally drives Wasmtime deadlines.
  Dropping the guard stops its worker. No clock or additional permission is enabled by default.
- **Build identity** — `rhiz version` and `rhiz doctor` report the release and Git revision.
  A different build starts a new epoch when usage recording is enabled.
- **Query coverage** — `rhiz usage queries` counts matching records with and without text
  by epoch before applying `--top`. `count` still describes the returned rows.
- **Expanded search** — `rhiz search --expand` checks authorization and scope before ranking,
  even offline. Semantic matches need not share keywords with the query.
- **Import drift** — `rhiz migrate-rust --stage drift --from export.json` checks a closed store
  without importing. A pending WAL needs `--import-report` evidence or yields `unknown`.
- **Validity** — `rhiz search --validity-at-ms` annotates visible versions without changing rank
  or reconstructing history. It is unavailable in batch mode.
- **MCP provenance** — `smart_search` returns guarded per-hit evidence in a second text block.
  The ranked array stays first and tool inputs are unchanged.
- **Planning preview** — `rhizoma_planning::preview_plan` orders authorized, single-scope pending
  intentions, reports omissions and degradation, and executes nothing. Planning is opt-in.
- **Checkpoint evaluation** — `rhizoma_retrieval::evaluate_checkpoints` reports recall@k, contradictions,
  forgetting and relevant hits per 1,000 supplied tokens for one labelled query. Undefined ratios return `None`.

### Changed

- **Sandbox runtime** — Upgraded optional Wasmtime from 32.0.0 to 52.0.1 after security advisories.
  Sandbox builds now require Rust 1.98. The default build still targets Rust 1.85.
- **Search limits** — Above 256 eligible records or 512 KiB, expansion keeps the best lexical
  candidates during the scan. A provider failure still leaves keyword search available.
- **Embedding waits** — Connections, partial transfers and retries share a 30-second default per call.
  Each cache waits at most half the configured timeout, capped at two seconds.
- **Storage** — Transactional lexical postings narrow selective reads. Stale indexes rebuild in
  resumable pages, with read-only progress in `doctor` and a scan fallback for older writers.
- **Startup verification** — Ordered history is checked once across disjoint record ranges,
  preserving report order and falling back to inline verification when helpers are unavailable.
- **Repeated work** — The ledger reads tails in reverse blocks and indexes full audit rows without
  changing order or duplicates. Identical cold document texts share one embedding per pending batch.

### Fixed

- **Quarantine** — Expanded and model-backed searches and related-memory retrieval exclude
  quarantined records. Studio and local keyword review can still inspect them.
- **Ledger integrity** — Writers serialize sequence allocation across appends and rotation.
  Retention refreshes persisted state under the same lock to preserve concurrent entries.
- **Local diagnostics** — With the local-only guard enabled, `doctor` skips disallowed endpoints
  before DNS resolution and checks resolved addresses before connecting.
- **Installer** — Both offline builds and explicit cache population use `--locked` to prevent
  silent dependency changes.
- **MCP validation** — Removed needless borrows in the intention error mapper.

### Tests

- **Regression coverage** — Tests exercise incremental build attribution, timeout overrides,
  partial responses, concurrent cache waits, lexical degradation and installer lock enforcement.
- **Isolation** — Tests verify that `doctor` checks resolved addresses before connecting
  and that a managed sandbox clock interrupts a guest and can be stopped and restarted.

### Docs

- **Local use** — Clarified the quick start and the optional model hook for Gaia.
  A matching import fingerprint alone does not establish record-by-record integrity.

---

## [2.5.0] - 2026-12-27

### Optional pacing for sequential inference jobs

Rust callers can use `rhizoma_ai::pacing::BatchPacer` to space requests without merging queries. Keep one instance per upstream quota pool. At 120 requests per minute, starts are at least 500 ms apart.

- Use `try_start` for non-blocking admission or `run` to set a local wait budget. A rejected request is not sent.
- Apply a validated cooldown with `defer_for`. A delayed hint cannot shorten an existing hold.
- Inspect admitted calls and local sleep separately. The budget does not cover network latency or server queuing.

This release does not change interactive search, indexing, memory storage, CLI or MCP contracts. No migration, model download or proxy configuration change is required.

## [2.4.0] - 2026-12-27

> **Sync** — A rejected remote batch no longer leaves a partial prefix. For local
> peer files, authenticate the sender outside Rhizoma before importing.

### Added

- **Author-specific exchange** — `export_authored_json` excludes relayed operations.
  `import_oplog_json_from` checks every stamp against the host-supplied actor; it does not verify signatures.

### Fixed

- **Atomic batches** — SQLite commits the operation log and conflict projections together before publishing staged state.
- **Bounded gaps** — Up to 1,024 out-of-order operations may remain pending across actors. Deliver missing counters first if a batch is refused.
- **Index integrity** — In-memory verification detects stale update times that can change the order of tied results.

### Changed

- **BM25** — Queries with no matching postings skip corpus statistics. Matching queries reuse document metadata without changing the scoring formula.

### Tests

- **Recovery** — Tests cover rollback, duplicate delivery, sender mismatch and catch-up from retained author files after compaction.
- **Workspace** — Dependency checks include aliases and platform-specific entries. The standalone fuzz lockfile matches the server dependencies.

### Upgrade notes

- **Before compaction** — Synchronize every peer or preserve the required history per author. Pruned operations cannot be recovered from a subsequent delta alone.
- **Resource use** — Atomic remote batches stage the current state and retained log in memory. The pending limit is not a byte limit.

---

## [2.3.0] - 2026-12-27

The server hot-path performance wave: repeated work on the search, export,
observability and view paths becomes O(1) — `export_view` memoized by the
store write counter, the sidecar cache tag served from an incremental
fingerprint cache, usage-ledger aggregates maintained incrementally, O(1)
id-to-index lookups in the retrieval engine stages and O(1) layout-cache
hits in the GPUI viewer — the sidecar follow-ups land, the caretaker
working window covers the global scope, and accepted loopback sockets are
restored to blocking mode.

> **Highlight** — the server's repeated-work paths are now O(1): a repeated
> export with no write and no caretaker change is a byte-identical O(1) memo
> hit, the sidecar cache tag is O(1) per row on warm searches, and the
> usage-ledger aggregates no longer rebuild from every record; the accepted
> socket fix ends the intermittent empty-response flake under load (targeted
> stress, own scenario: 408 passed / 0 failures over 8 rounds, where the
> pre-fix code reproduced in round 4).

### Added

- **Sidecar follow-ups: observable stats, bounded gate, dirty journal** —
  `SidecarStats` counters (hits/misses/persistence_failures) surface through
  the status surface with an honest unavailable reason; the per-source
  single-flight gate gains a bounded 30s wait (`EMBED_GATE_TIMEOUT`) that
  never holds the gate or state lock; journal-dirty tracking stops a clean
  early-return from rewriting the journal; the loopback latency harness
  prints a machine-readable `RZ_LOOPBACK_HARNESS` SKIP/MEASURED discriminator.
- **Caretaker working window covers the global scope** — the server seam
  passes `Scope::Global` to the Gaia service at both construction sites, so
  the window covers active global records regardless of owner; the acting
  agent stays local for readability checks and trace/audit attribution.

### Changed

- **`export_view` memoized by the store write counter** — a repeated export
  with no write and no caretaker change is an O(1) hit returning a
  byte-identical document; hit/miss surface as additive FASE-8 metrics counters.
- **Incremental fingerprint cache for the sidecar cache tag** — the per-row
  FNV-1a tag is O(1) per row on warm searches and recomputed only when the
  record changed; invalidation keys on the record's own bi-temporal record
  time, so a commit-to-counter lag window can never cache a stale tag; the
  tag format stays byte-identical.
- **O(1) usage-ledger aggregates** — per-epoch counters are maintained
  incrementally instead of rebuilding from every record on each call; the
  prune, tombstone and rotation paths are audited to change nothing that
  affects them.
- **O(1) id-to-index lookups in the retrieval engine stages** — the semantic,
  graph and bm25 stages build a first-occurrence-wins id→index map once per
  stage instead of scanning the candidate list per hit; stage outputs
  (scores, order, tie order) are pinned byte-identical.
- **O(1) layout-cache hits and cached cluster aggregation in the viewer** —
  a pinned digest memo makes identity checks O(1) by pointer and a
  `ClusterCache` reuses the no-relations aggregation across frames with the
  same visible set; bare borrow paths recompute exactly as before.
- **Workspace lints cleared for real** — the last pre-existing clippy errors
  are fixed without allow attributes or behavior changes, and the retrieval
  sampling test is rustfmt'd; workspace clippy, fmt and tests exit 0.

### Fixed

- **Accepted loopback sockets restored to blocking mode** — on macOS/BSD
  `accept()` hands the new socket the listener's `O_NONBLOCK` flag, so the
  read/write timeouts were ignored and the first read could return a
  spurious `EAGAIN`, closing the connection with no response; accepted
  sockets are now set back to blocking so the intended timeouts are honored.
  Targeted stress (4 raw-socket binaries x 32 threads + 24 CPU hogs, 8
  rounds): 408 passed, 0 failures — own scenario, labelled; the pre-fix code
  reproduced in round 4.

### Tests

- **Byte-identity pins for every O(1) path** — retrieval stage outputs, the
  export hit/miss byte-identity and the frozen export shape, ledger
  aggregates against a fresh-build oracle across the full lifecycle and a
  real >1 MiB rotation, and fingerprint put/remove/reuse/reopen with warm
  no-recompute; the frozen contract pins stay intact.

### Docs

- **README re-baselined to the shipped state** — the release section, the
  observed test count and the HEAD pin are re-based from an observed
  `cargo test --workspace --offline` run; legacy surfaces and banner verified
  intact.

---

## [2.2.0] - 2026-12-27

The embedding-sidecar and Gaia-visibility release: the persisted ADR-007 embedding sidecar
makes repeated identical semantic searches ~16x faster warm (own-scenario measurement), the
GPUI viewer gains a Gaia panel with real-time layouts and reliable search, and the
usage-telemetry, MCP and installer waves close their advisory findings.

> **Highlight** — the ADR-007 embedding sidecar is wired into the live search path: a
> repeated identical semantic search serves cached corpus vectors with zero embedding
> computation — measured ~16x faster warm on an own scenario (single runs, labelled).

### Added

- **ADR-007 embedding sidecar in the live search path** — repeated identical semantic
  searches serve cached corpus vectors with zero embedding computation; a corrupt or
  missing sidecar degrades to recompute.
- **Gaia block in the `rhizoma-view/1` export** — an additive `gaia` key carries the
  caretaker status report and a bounded 200-action timeline; unconfigured state degrades
  to `available: false` with a reason, and the CLI export resolves Gaia settings.
- **Gaia panel in the GPUI viewer** — a rail section with a per-run grouped action
  timeline, counters, audit and quarantine, and an honest unconfigured state; the parser
  accepts both real export shapes.
- **Usage-ledger mining and maintenance** — `rhiz usage queries` mines queries from the
  ledger, `prune` tombstones by test/query/date, `compact` writes per-day aggregation
  archives and `paths` reads out the resolved ledger.
- **Ledger rotation and test telemetry** — the ledger rotates at 1 MiB into dated
  siblings without losing records; `NAN_TELEMETRY_MODE`/`NAN_TELEMETRY_SAMPLE` tag and
  sample test telemetry.
- **Telemetry view in the GPUI dashboard** — an embeddable view computing the
  telemetry-review aggregates (empty and degraded rates, p95, per-day series) with the
  decision-gate verdict, mounted via `--ledger`.
- **MCP semantic-provider composition** — the MCP server composes the configured
  embed/rerank providers from settings instead of degrading every search to lexical-only.
- **The installer ships `rhizoma-mcp`** — built and installed alongside `rhiz`/`jai-ctx`
  through the existing atomic pipeline, ending the manual-copy practice behind the
  stale-signature crash.
- **Real graph data in the export** — `export_view` emits real edges from record
  relations, layers from the kind taxonomy, valence from metadata and flagged/superseded
  state, additive within `rhizoma-view/1`.
- **Viewer layout foundations** — the swimlane anchor derives from the corpus minimum
  date, loopback hosts parse strictly, and a bounded deterministic layout cache keeps
  positions byte-identical.

### Changed

- **MCP child-bridge hardening** — the child environment is allowlisted (Rhizoma family
  plus system basics) so ambient secrets never reach it; a settings value wins over an
  inherited env var; a missing `rhizoma-mcp` binary degrades gracefully.
- **Sidecar hardening** — embedding runs outside the state lock behind a single-flight
  gate; journal-only frames survive reopen; observable counters surface persistence
  degradation; failed writes reclaim their temp file.
- **CLI transport split** — the transport moves into a library with thin `rhiz`/`jai-ctx`
  wrappers; bin names, argv handling, exit codes and the JSON stdout contract are
  unchanged.

### Fixed

- **Owner-reported viewer defects** — the time axis renders the real domain instead of
  1970; search is deterministic with a match count; swimlanes place nodes by real time;
  edge-less stores cluster by kind/layer/day; the inspector is readable.
- **Import timestamps** — naive UTC instants from the Engram source parse deterministically
  instead of degrading to epoch 0, and an additive idempotent `repair_record_timestamps`
  repairs epoch-0 records in one transaction.
- **Tilde `localStorePath`** — tilde expands at the settings resolution point, so a bare
  `rhizoma-mcp` launch no longer opens a literal `~/...` store, and a tilde path is
  refused when home is unknown.
- **Usage-ledger and redaction advisories** — rotation-aware rewrite with epoch re-emit
  and per-event sampling; conservative secret redaction before truncation; tombstone audit
  lines; split retention semantics; a payload redactor that keeps emitted JSON valid.
- **Usage verb honors the host ledger opt-in** — host settings and environment heads
  enable the ledger, not just the per-invocation `--enabled` flag.
- **Installer advisories** — under `--no-build` a missing `rhizoma-mcp` skips with a
  warning instead of failing, the PATH claim is emitted only when verified, the version
  falls back loudly, and `--uninstall` restore is atomic.

### Docs

- **rustdoc warnings resolved** — `cargo doc` emits zero warnings in the workspace and
  gpui-memory-view.
- **Tombstone exclusion disclosed** — the usage verb help and ledger disclosure state that
  aggregates exclude tombstoned/stripped records.

### Tests

- **Independent-verifier probes for the sidecar** — zero embed calls on repeated identical
  search, journal survival across reopen, single-flight under a blocked slow embed, temp
  reclaim under two failure modes, removal durability and mid-batch invalid-vector
  persistence.
- **Wave pins from independent verification** — S5 threading/mining probes, T8
  redaction/audit/retention probes, the MCP capability and cache pins, the sanctioned
  mined-query ledger contract, and a deterministic same-second rotation probe.

### Benchmarks

- **Sidecar warm-latency measurement** — real loopback 0.6B over 120 records: cold
  58.2/60.8 ms vs warm 3.48–3.73 ms (~16x); a fake provider proves zero new embed calls
  on warm searches. Own scenario, single runs, labelled.
- **Viewer performance observed** — the real 935-node export and a 10k synthetic stay far
  under a 60fps frame.

---

## [2.1.0] - 2026-12-25

### Added

- Headless store bridge for `rhiz export-view`: `--store PATH` (or the configured `localStorePath` when no source flag is given) reads the LocalStore's rows read-only through the same additive `export_store_rows()` seam Studio's export route uses, validates the `rhizoma-view/1` document through the exporter's own validation, and writes it atomically to `--out` with a `{out, schema, nodes, edges, store}` receipt — the GPUI demo's `--fixture` can consume the store's document without Studio running (`--store` and `--from-file`/`--demo` are mutually exclusive; existing export behavior and pins untouched). The crate-side `--url` live loader lands in the same unreleased wave.
- feat: the usage-telemetry wave — the opt-in durable usage ledger: the host keys `ledgerEnabled` / `ledgerPath` with the environment heads `RHIZOMA_LEDGER_ENABLED` / `RHIZOMA_LEDGER_PATH` (off by default; a leading `~` in `ledgerPath` expands against the home on both heads; an enabled approval without a path is a loud refusal, never a silent default), append-only epoch-stamped JSON Lines records that store query and record content only as fixed-width digests with redacted, bounded raw payloads, and retention pruning that removes raw payload fields only — aggregates and epoch metadata always survive.
- feat: `rhiz usage` — the ledger readout `report` and `epochs`, the benchmark harness `bench [--compare BEFORE AFTER]` (nearest-rank p50/p95/max per recorded stage, optional before/after delta of two versions or epochs) and the opt-in-gated write `prune [--before-seq N]` (the default boundary prunes nothing); the observed bench numbers are recorded in `rhizoma-observability/benches/RESULTS-usage.md` — an own scenario over a synthetic seed, no real-usage claim.
- feat: the product-health panel `rhizoma-health-panel/1` — a pure composition of caller-hand-in sources (usage ledger snapshot, memory-health counts, Gaia caretaker state, doctor report) into the optional `retrieval` / `memory` / `gaia` / `product_checks` sections; absent sources are reported absent, never as zero; no I/O, clock or randomness, and no record content enters the panel.
- fix: the read path composes the configured semantic providers — the CLI and server search engage the settings-gated embed/rerank composition (`LiveEmbeddingSource`, fresh per search) when the endpoint is configured; an unconfigured or local-only-refused host keeps the audited keyword floor byte for byte.

### Changed

- The install path is untouched by the usage-telemetry wave: `./install.sh`, the `rhiz`/`jai-ctx` launchers and the shipped Pi/Gentle Shell extension copies are unchanged.
- Bridge hardening (lineage review-8fa7eb761bba2474, both sides): the crate's live loader now bounds connect (10s) and read (30s) timeouts and caps the response body at 64 MiB — stalling or hostile servers are honest errors, never a hang or exhausted memory — the demo warns loudly on non-loopback `--url` hosts that the transport is plain HTTP (no TLS, loopback is the documented endpoint), and `--url` together with `--fixture` is now a usage error (exit 2) instead of a silent precedence; `rhiz export-view --store` warns on stderr when the store file is missing and its receipt gains the additive `store_existed` key (exit code and the empty-document convention unchanged).

---

## [2.0.0] - 2026-12-25

The Rust migration, FASE 0–9. The Rust workspace is the shipping implementation. G10 was
executed 2026-12-25 under owner decision; the Python transition state was removed from the
repository and the host, reversible via the retained backup.

### Added

- feat: 18-crate Cargo workspace (FASE 1) with the `workspace_dag` policy test enforcing the
  dependency DAG, the heavy-crate rule and acyclicity; `rhizoma-domain` (records, the 8 kinds,
  bi-temporal types, closed reason vocabulary, config chain `RHIZOMA_*` > `JAI_CTX_*` > `NAN_*`,
  compatibility contracts) and `rhizoma-observability` (redaction by construction, bounded
  local-only sinks, no exporter).
- feat(storage): canonical SQLite store as single source of truth (FASE 2) — `PRAGMA user_version`
  migration chain (schema v1), additive sync/multi-agent DDL applied on every open without a
  version bump, WAL, `verify()`, version-gated atomic backup/restore/compact, and the import
  module with probe/backup/transform/resume/verify stages.
- feat: derived indexes rebuildable and verified equal — FTS5 tables (`unicode61`,
  `tokenchars '_'`), exact inverted keyword index, opt-in IVF sidecar (snapshot v1), exact cosine
  scan as the default path (`rhizoma-index`, `rhizoma-vector`).
- feat: memory engine and retrieval (FASE 3) — write path with provenance and scope enforcement,
  importance/confidence signals, contradiction rules, provider tiers (`Deterministic`,
  `LoopbackHttp`, `LocalInProcess`, `RemoteHttp`) with a consent gate that refuses before any
  socket, token-budgeted context packing.
- feat: the three surfaces (FASE 4) — `rhizoma-server` (std-only loopback HTTP/1.1 server,
  service layer, Studio bundle), `rhizoma-mcp` (stdio JSON-RPC, frozen tool names and schemas),
  `rhizoma-cli` (`rhiz` and the legacy alias `jai-ctx`; one JSON document on stdout, exit codes
  0/1/2, credentials never printed).
- feat: cognitive capabilities (FASE 5) — `rhizoma-consolidation` with plan journal and
  `revert(plan_id)`, the bounded Gaia caretaker (provision/run/review/cure/reorder/purge/restore/
  expire/status/trace/cron) behind the `gaiaEnabled` opt-in gate, predictive warm-up, feedback
  ledger neutral by default.
- feat: local inference (FASE 6) — the non-default `local-inference` feature of `rhizoma-ai`
  formalises the jai-inference/omlx loopback proxy (`http://127.0.0.1:8082/v1`, keyless) as the
  `LocalInProcess` tier with zero new crates; the deterministic floor answers with no model at
  all.
- feat: extension sandbox (FASE 6) — the non-default `sandbox` feature of `rhizoma-extensions`:
  Wasmtime component model pinned to `=32.0.0` (declared MSRV 1.84.0, inside the workspace 1.85
  invariant), deny-by-default capability grants, fuel/epoch/memory ceilings, audit vocabulary.
- feat: multi-agent and sync (FASE 7) — `rhizoma-sync` with op-log, version-vector merge and
  conflict records; the CRDT decision is a hand-rolled per-field merge with zero CRDT crate
  dependency (ADR-017); the 75-cell isolation matrix (3 visibilities × 5 grant states ×
  5 operations) enforced at the storage query layer and gated again at the service layer.
- feat: Studio and observability (FASE 8) — loopback-only server with the Host/Origin gate,
  opt-in admin mode (per-session token printed only to the local console, closed write-route
  allowlist), `rhizoma-view/1` export (legacy `jai-memory-view/1` still accepted), per-stage
  retrieval trace with scores and latency, doctor diagnostics.
- feat: migration pipeline (FASE 9) — the `migrate-rust` verb (dry-run probe, mandatory backup
  bundle, batched import with the `import_runs` resume journal, index rebuild, verify, integrity
  report, restore rehearsal); `docs/deployment/` install, cut-over and cleanup documentation.
- feat: FASE 9 Rust distribution installer (`install.sh`) — offline-capable, idempotent
  build-and-install of `rhiz`/`jai-ctx` (`--dry-run`, `--check`, `--prefix`, `--no-build`,
  `--allow-online-fetch`, `--uninstall`), timestamped backup of Python-era shims before
  replacement, ownership manifest, read-only `--check`; the Python transition state was removed
  under the explicit G10 owner decision of 2026-12-25 (see the retirement entry under Changed).
- feat: G9 production migration completed — `rhiz migrate-rust` imported 904 records
  (`pending=0`, `rejected=0`, 90 cache rows skipped, `verify.clean=true`); deterministic
  re-import byte-identical; backup restored in rehearsal; retained backup at
  `~/.local/share/rhizoma2/backups/import-1-75b668d0816bb578`. G10 was executed 2026-12-25
  under owner decision; the Python transition state was removed from the repository and the
  host, reversible via the retained backup.
- feat(planning): `rhizoma-planning`, the opt-in planning engine — turns Rhizoma memory into a
  validated planning problem, solves it with a deterministic greedy floor that always answers,
  and records the plan and its outcome back; ships inert (`PlanningConfig::default().enabled
  == false`) and pure (no clock, randomness, I/O or network). No product surface changed: no
  MCP tool, CLI verb or server route was added.

### Changed

- docs: `README.md`, `ARCHITECTURE.md`, `CONTRIBUTING.md` and this changelog are rewritten
  Rust-first; `docs/` remains local-only material (git-ignored).
- changed: the GPUI view package is named `rhizoma-view`; documents carrying the legacy
  `jai-memory-view/1` schema id keep loading.
- changed: the Python system remained installed and untouched throughout the transition; no
  Python capability was retired without an explicit human decision — G10 was executed
  2026-12-25 under owner decision; the Python transition state was removed from the repository
  and the host, reversible via the retained backup.
- changed: G10 executed 2026-12-25 under owner decision — commit `847421f`
  chore(rhizoma-2): retire Python transition state (G10), 305 deleted files. Removed from the
  repository: `src/`, `tests/`, `bench/`, `tools/`, `pi/rhizoma`, `pyproject.toml`,
  `.pytest_cache`, `.venv`; from the host: the installed extension copies
  (`~/.pi/agent/extensions/rhizoma`, `~/.gentle-shell/agent/extensions/rhizoma`), the three
  installed skills (`rhizoma-master`, `telemetry-review`, `memory-standard-migration`), the
  legacy settings files (`rhizoma.json`, `jai-context-retrieval.json`, `smart-retrieval.json`)
  and `~/.local/share/rhizoma2/installer-backups`. Reversible via the retained backup at
  `~/.local/share/rhizoma2/legacy-retirement-backup/20261225T121006Z/` (`repo-legacy.tar.gz`
  sha256 `57cbe2118fc11143c1a3f9735095f249dadec8343991f17dd568fd5ab1cdb6b4`,
  `host-artifacts.tar.gz` sha256
  `fd2d158d86667185844612428bb540793c19bc415044c9a833b53b473bc88b7d`, `MANIFEST.txt` with
  restore commands); the migration backup at
  `~/.local/share/rhizoma2/backups/import-1-75b668d0816bb578` is retained. Post-retirement
  verification: `cargo test --offline` 1312 passed / 0 failed; `./install.sh --check` rust=2,
  conflicts=0; `rhiz doctor` ok; `RHIZOMA_LOCAL_STORE_PATH=~/.local/share/rhizoma2/store.sqlite3`
  makes the migrated 904-row store available to the CLI (`rhiz search --query ...` smoke OK,
  keyword floor with honest `no_semantic_provider` disclosure). These were pre-release checks;
  the 2.0.0 tag was subsequently published on 2026-12-25.

### Fixed

- No defect fixes are claimed for the Rust surfaces: the audited behaviour is pinned by
  contract-freeze tests (tool schemas, result keys, reason vocabulary, exit codes, export schema
  ids) rather than changed. The Python-era retractions and corrections stay on the record in
  `docs/benchmark.md` §8 (local-only material).

### Tests

- test: `cargo test --offline` observed 1312 passed / 0 failed at HEAD `2c764fb` (commit
  record; the 1300 figure in `docs/benchmark.md` §53.2, local-only material, is the earlier
  FASE 8 baseline).
- test: Studio/guard/asset contract at 62 tests (requirement ≥ 60); export schema compatibility
  at 3 tests (`rhizoma-view/1` emitted, `jai-memory-view/1` accepted); `rhizoma-observability`
  at 55 tests.
- test: the 75-cell isolation matrix pinned at both the storage and service layers; merge
  properties (commutative, associative, idempotent, convergent) pinned in `rhizoma-sync`; the
  `workspace_dag` policy test green and cycle-sensitive.

### Benchmarks

- bench: `cargo bench -p rhizoma-server --bench studio_bench --offline` (seed 42, 10 000 records,
  stdlib only): paged list 24.186 ms median, graph 30.413 ms, timeline 27.733 ms; trace overhead
  on retrieval measured (search 35.192 ms / explain 64.931 ms / trace route 67.579 ms medians).
  Own-scenario, single-machine numbers — not a published-quality result and not a paired-gain
  claim against any earlier phase or Python baseline (`docs/benchmark.md` §53, local-only).
- bench: local inference and sandbox measurements recorded in `docs/benchmark.md` §51
  (local-only): embed p50 36.2 ms / rerank p50 121.0 ms on the measuring host; sandbox per-call
  overhead 0.042 µs (no host call) to 0.459 µs (two allowed host calls), medians.
- bench: `[pending]` — the FASE 9 full performance suite re-recorded at 1k/10k/100k is not
  claimed here. The production migration run and the Rust installer in `install.sh` are
  implemented (see Added); G10 was executed 2026-12-25 under owner decision — the Python
  transition state was removed from the repository and the host, reversible via the retained
  backup.

---

## [0.10.0] - 2026-12-24

The dashboard observability wave turns the Studio inspector into a real observability surface while keeping every hard constraint: zero dependencies, loopback-only, read-only by default, admin opt-in untouched.

> **Highlight**: `/api/episodes` now pages and filters at the SQL level (`limit`/`offset`/`q`/`tag`, bounded default page of 50, max 500) with search/tag/prev/next controls in the UI; an opt-in live-refresh toggle (default OFF) re-renders the active view with a last-updated stamp; the context view shows a token-budget bar whose per-item shares sum exactly to `tokens_used` plus the dropped-items list; `/api/retrieval-explain` items carry score bars, per-term component evidence and per-stage latency (candidates/scoring/ranking) with scores and order byte-identical and an honest vector disclosure; and a read-only `GET /api/export/view` serves the `rhizoma-view/1` document through a new additive `export_store_rows()` seam with a download button in the header.

### Added

- Studio memory browsing: SQL-level paging and filters on `/api/episodes` (escaped `LIKE` for `q`, `json_each` exact-tag match, `LIMIT`/`OFFSET`), bounded default page, search/tag/prev/next UI controls.
- Opt-in live-refresh toggle with last-updated stamp (default OFF, stdlib JS only).
- Token-budget visualization: budget bar, per-item token share table (shares sum exactly to `tokens_used`), dropped-items list.
- Retrieval trace panel: per-item score bar, per-term component evidence, per-item scoring latency and top-level per-stage latency; honest `has_vectors`/`vector_disclosure` line; keyword-only disclosure preserved.
- Read-only `GET /api/export/view` serving the `rhizoma-view/1` document via the additive `export_store_rows()` seam in `memory_view_export.py` (schema id and existing export behavior untouched) plus a stdlib-JS download button.
- Hash deep-linking (`#/<view>`, `#/episodes/<id>`, `#/provenance/<id>`, `#/why-retrieved/<query>`) with a structured memory detail panel (raw JSON behind a toggle) and provenance / retrieval cross-links.
- Gaia action timeline: inline-SVG timestamp axis over `/api/gaia/decisions` with hover labels and an op-colored legend; quarantine rows gain restore buttons behind a confirm step; admin apply becomes two-step (read-only `GET /api/admin/gaia/preview` plan, then confirm).
- Visual month timeline (12-month heat strip with closed-month marks, month-click filters the episodes view) and a deterministic radial graph SVG ported closed-form from the GPUI crate's layout, behind a graph/table toggle.

### Changed

- `SqliteStoreView.rows` gained the paging/filter seam; the in-repo `FakeStore` mirrors the same semantics in its provider-seam pins.
- Suite baseline moved 3882 → 3926 passed (283 subtests unchanged), 0 failed, observed at every slice and in the final spot-check.

### Fixed

- Hardening pass closing all eight advisory findings of the slice-A review: the studio now binds the additive public `item_token_share()` seam in `context_builder` instead of private helpers; `/api/episodes` guards fold into the shared bounded helpers with byte-identical messages; the tag filter is pinned against a real LocalStore-seeded database; a 21-query parity pin ties the FakeStore seam to the real SQL view; LIKE `%`/backslash escapes are pinned; the live-refresh JS serializes renders and stops its timer on navigation/pagehide/visibility; token-share sums are pinned on dropped-items and single-item bundles too.
- Three pre-existing inline-JS syntax errors (unescaped quotes) that made the served studio script unparseable in a browser are repaired; a pin runs `node --check` on the served script.

### Docs

- The master skill gained the «Local installation workflow (full power, with or without Engram)» section: install, keyless local-inference preset, full-power opt-in knobs (`RHIZOMA_ANN`, `RHIZOMA_KEYWORD_INDEX`, `RHIZOMA_ENGRAM_BOUND`, `RHIZOMA_EMBED_PARALLEL`), verification chain and the loopback-is-not-authentication note.

---

## [0.9.0] - 2026-12-24

The package-architecture wave: the library becomes the `rhizoma` package,
comment quality is tightened without losing any durable evidence, and the
local-inference experience gains its security note and capability switches.
Suite 3882 passed / 283 subtests / 0 failed.

> **Highlight** — `src/` becomes the `rhizoma` package: the 49 library modules
> move under `src/rhizoma/` grouped by responsibility (`core/` retrieval
> engine, `memory/` memory OS, `context/` assembly, `surfaces/` inspector and
> guardrails), a flat re-export shim keeps every old import surface alive, and
> the facade loads lazily through the package `__init__` — defaults and the
> public import surface byte-identical, `dependencies = []` unchanged.

### Added

- **The `rhizoma` package layout** — the library modules move under
  `src/rhizoma/` grouped by responsibility (`core/`, `memory/`, `context/`,
  `surfaces/`), with a flat namespace-copy shim per moved module so tests,
  tools and the legacy shims keep importing the old flat names.
- **Capability switches in the shipped preset** — `modelPlacement` and
  `outputGuardrail` ship as `null` in `settings.example.json` (null emits
  nothing; the literal-1 rule unchanged) and the key-order pin records them.

### Changed

- **Recursive packaging pin** — `tests/test_packaging.py` walks `src/`
  recursively: every module is inside a declared package or a registered
  py-module, stale entries and duplicates are flagged.
- **Comment-quality pass** — nine modules lose thinking-out-loud blocks, code
  restatements and stale comments; every piece of durable evidence (contract
  pins, commit SHAs, measured numbers, knob and shim names) is kept.
- **Bench and tools re-pointed** — the instruments patch, mutate and read the
  real package modules instead of the shims; the mutation instrument
  reproduces the recorded candidate_store baseline (11/12 = 0.917) from the
  real module.

### Fixed

- **Keyless-availability tests scrub the host environment** — the two
  `is_available()` tests use the scrubbing fixture, so a host `NAN_API_KEY`
  can no longer make a keyless remote endpoint resolve as available.

### Docs

- **Loopback is not authentication** — the README documents that a loopback
  endpoint restricts reachability to the local machine but does not
  authenticate between untrusted processes or users on the same machine, and
  sharpens the positioning line (hybrid search for agent memory and RAG).

---

## [0.8.0] - 2026-12-23

The local-inference wave: Rhizoma runs keyless against a loopback inference
endpoint for embeddings and rerank, the shipped settings example pins the
complete keyless Jai inference preset, and the local key helper stays
local-only; suite 3881 passed / 283 subtests / 0 failed.

> **Highlight** — `NaNProvider` runs keyless against a loopback endpoint: it
> sends no `Authorization` header when `api_key` is falsy and
> `is_local_endpoint(base_url)` holds, and `is_available()` returns True for a
> loopback base URL without a key, while a remote endpoint without a key still
> raises; the shipped `pi/rhizoma/settings.example.json` pins the complete
> keyless preset (`localOnly: true`, `embedBaseUrl`/`rerankBaseUrl`
> `http://127.0.0.1:8082/v1`, `embedModel` `Qwen3-Embedding-8B-4bit-DWQ`,
> `rerankModel` `Qwen3-Reranker-0.6B`); suite 3881 passed / 283 subtests /
> 0 failed.

### Added

- **Keyless loopback inference for local embeddings and rerank** —
  `NaNProvider` accepts an installation that points a capability at a loopback
  endpoint with no key: `_post` omits the `Authorization` header when
  `api_key` is falsy and `is_local_endpoint(base_url)` holds, and
  `is_available()` returns True for a loopback base URL without a key; a remote
  endpoint without a key still raises.
- **The complete keyless Jai inference preset in the shipped example** —
  `pi/rhizoma/settings.example.json` pins `localOnly: true`,
  `embedBaseUrl`/`rerankBaseUrl` `http://127.0.0.1:8082/v1`, `embedModel`
  `Qwen3-Embedding-8B-4bit-DWQ` and `rerankModel` `Qwen3-Reranker-0.6B`.

### Changed

- **Local inference settings kept out of version control** —
  `pi/rhizoma/settings.local.example.json` is untracked and git-ignored.
- **`/scripts/` git-ignored, key helper optional in `install.sh`** — the local
  key helper is no longer tracked; `install.sh` copies it only when it is
  present locally and reports it skipped otherwise.

### Docs

- **README documents local inference** — a local inference settings example
  and the local-versus-remote switching story sit alongside the shipped
  example.

### Tests

- **Local inference pinned** — `tests/test_local_inference.py` (8) and
  `tests/test_local_inference_contract.py` (3) pin keyless loopback embed and
  rerank with no `Authorization` header, `is_available()` True for a loopback
  base URL without a key, and the remote-without-key refusal; the
  shipped-example pins in `tools/settings/test_plugin_settings.py` are updated
  to the preset; suite 3881 passed / 283 subtests / 0 failed.

### Benchmarks

- **Local rerank on the natural corpus** — with `Qwen3-Reranker-0.6B`
  (n=78, top-20), recall@1 0.654 → 0.782 and recall@10 0.917 → 0.949;
  latency p50 ≈ 238 ms, p95 ≈ 302 ms after the omlx pinning change.

---

## [0.7.0] - 2026-12-23

The consolidation-and-optimization release: the consolidation-guarantees wave
closes the external re-evaluation's write-path and store findings —
conditional undo, recoverable migrations, the ANN immutability contract,
multiprocess WAL guarantees and atomic store creation — and the
search/embed/rerank optimization wave adds measured opt-in speedups with
every default path byte-identical; suite 3868 passed / 283 subtests /
0 failed.

> **Highlight** — `rhiz remember --undo` is now conditional (it compares the
> expected current state and refuses on drift) and `rhiz migrate` writes are
> recoverable after interruption; the opt-in parallel embedding fan-out,
> rerank cache journaling, `tiers()` partial selection and the persisted IVF
> ANN sidecar (641–1076x reload) land with byte-identical defaults, and ANN
> stays opt-in (default off) by decision; the suite reaches 3868 passed /
> 283 subtests / 0 failed.

### Added

- **ANN vector immutability contract and invalidation seam (S7)** —
  `src/ann_index.py` documents the pool-fingerprint immutability contract and
  adds the public `invalidate_pool_fingerprint()` to clear the single-slot
  cache; the default path is byte-identical when the seam is never called.
- **Non-secret provider settings keys (T15)** — the settings chain gains
  non-secret provider settings keys (model, top_n, endpoints); credentials
  stay env-only (hard rule) and an explicit environment value beats settings.
- **Additive sidecar versioning (T16)** — sidecar writes carry an additive
  version stamp; readers tolerate unversioned sidecars (treated as v1) and
  still refuse unknown versions loudly; the `migrate_sidecar` contract is
  unchanged.
- **Opt-in parallel embedding chunk fan-out (`RHIZOMA_EMBED_PARALLEL`, T4)** —
  chunk-level thread fan-out behind an env knob, default off; measured with a
  cold-latency arm.
- **Persisted IVF ANN build sidecar, wired into retrieval (T5, T5b)** — the
  IVF build is persisted to a fingerprint-invalidated sidecar and retrieval
  loads it instead of rebuilding; sidecar reload measured 641–1076x versus a
  rebuild.
- **Rerank cache journaling (T3)** — the embedding store's journal pattern
  extends to `RerankStore`; cache files stay byte-compatible; internal.

### Changed

- **`tiers()` partial selection and fused semantic-boost loop (T2)** —
  `heapq.nlargest(2)` partial selection plus one pass, and the semantic
  branch's boost/invalidation loops fused; output byte-identical, measured
  with `bench/efficiency_bench.py`.
- **ANN stays opt-in (default off) by decision (T6)** — the default-on
  question was gated on the measured recall evidence and decided: no default
  change.

### Fixed

- **Conditional undo drift guard and recoverable migration (S4, S5)** —
  `remember --undo` compares the expected current state before applying the
  inverse and refuses on drift; migration writes in `rhiz migrate` are
  crash-safe and recoverable after an interruption.
- **Atomic LocalStore creation fixes the version-0 brick (T13, T17)** —
  concurrent first creation of a LocalStore could leave an unusable
  version-0 store; creation is now atomic (independent verifier: 96/96
  first-attempt, quiet-path bytes identical).
- **Undecodable journal tail refuses loudly (T11)** — a SIGKILL landing
  inside a multi-byte journal character now produces the documented
  manual-review refusal (exit 1, journal named, marker preserved, journal
  untouched) instead of leaking an unhandled codec error.

### Docs

- **The 0.6.7 skills claim corrected** — the 0.6.7 section now matches the
  local-only owner decision at `4cf4f1d` instead of claiming the three skills
  are tracked in-repo.

### Tests

- **Multiprocess SQLite/WAL guarantees pinned (S6)** —
  `tests/test_multiprocess_wal.py` (576 lines): concurrent writers land
  whole-or-absent, WAL-leg fingerprint invalidation is exact in both
  directions, and `content_fingerprint()` is stable across checkpoint.
- **Concurrent first-creation race pinned (T13)** — the concurrent
  first-creation behavior of LocalStore is pinned by tests alongside the
  atomic-creation fix.

### Benchmarks

- **ANN on/off Recall@K and latency instrument (S8)** —
  `bench/ann_onoff_bench.py` with its test file records recall@1/@10 and
  latency with ANN on vs off on an own scenario; no published-corpus quality
  claim.
- **Multilingual corpus instrument (T12)** — EN/ES/FR/DE with 10 hand-crafted
  queries each at sizes 240/960: full-set equality 100% everywhere, decline
  rates en 0.30 / es-fr-de 0.40; hand-crafted and small, not a natural
  corpus.
- **Rerank isolation / depth-curve / find_related-ANN evidence arms (T1)** —
  rerank isolation sub-ms (offline stub); find_related ANN ~3.6x at 95%
  top-1; ANN nprobe=8 5.9–16.8x at recall 1.0.
- **Mutation allowlist (T14)** — the mutation report splits survivors into
  documented-equivalent and true, never hiding a survivor, and scores both
  ways.

---

## [0.6.7] - 2026-12-22

The identity wave: the three agent skills are confirmed local-only —
installed globally by the sync tool and deliberately untracked — the
README-pinning tests are realigned with the 54-line README, and the banner
becomes a mycelium-identity SVG in a static and an animated variant.

> **Highlight** — the three agent skills (`rhizoma-master`, `telemetry-review`,
> `memory-standard-migration`) live under `.agents/skills/` as local-only
> material, installed globally by `tools/settings/sync_installed_extension.py`
> and deliberately kept out of the repository per the owner decision at
> `4cf4f1d`; the three README-pinning tests are realigned with the 54-line
> README; and the banner is rebuilt as a mycelium-identity SVG — a static
> variant for the README and an animated one with SMIL root growth, node
> pulses and travelling signal pulses — reusing the promo identity (teal
> `#3ee6c4` roots, periwinkle `#7aa2ff` tips, near-black `#070b12` field,
> Fraunces wordmark); suite 3684 passed, 0 failed.

### Added

- **The three agent skills are local-only material** — `rhizoma-master`,
  `telemetry-review` and `memory-standard-migration` live under
  `.agents/skills/` locally and are installed globally by
  `tools/settings/sync_installed_extension.py`; `.agents/` is git-ignored and
  the skills are deliberately kept out of the repository and GitHub, per the
  owner decision at `4cf4f1d`.
- **The mycelium-identity banner SVGs** — `assets/rhizoma-logo-banner.svg`
  (static, zero animation elements) for the README, and
  `assets/rhizoma-logo-banner-animated.svg` (SMIL growth, node and signal
  pulses) for web and social. Both are self-contained and well-formed XML.

### Changed

- **The README banner points at the static SVG** — GitHub sanitises SVG
  animation, so the README references the static variant; the animated one
  stays a web/social asset.
- **The three README-pinning tests are realigned** with the 54-line README,
  keeping their assertions substantive (single-source-of-truth, studio
  limits, installer/skills wording) rather than vacuous.

---

## [0.6.6] - 2026-12-22

The S6 wave: the Engram bound knob reaches the settings bridge, the ANN
pool fingerprint drops from O(N*d) to O(N) (21x measured on a 5000x64
pool), and the README is synthesized from 413 lines to 54.

> **Highlight** — the S6 wave: `RHIZOMA_ENGRAM_BOUND` is mapped into the
> settings bridge as `engramBound` (the example ships `null`, the opt-in
> off unless set), the ANN pool fingerprint derives its signal from
> `(n, dim, per-row (id(v), len(v)))` — 8.91 ms cold vs 0.43 ms on a cache
> hit, about 21x — and the README is synthesized from 413 lines to 54;
> suite 3684/283/0.

### Added

- **`RHIZOMA_ENGRAM_BOUND` / `engramBound` — the Engram bound knob reaches
  the settings bridge (S6 T1, S6 T4)** — the opt-in env knob is mapped into
  the settings bridge and appears as `engramBound` in
  `pi/rhizoma/settings.example.json` with the value `null`: the opt-in is
  off unless explicitly set, and `null` or an absent key emits nothing.

### Changed

- **ANN pool fingerprint drops to O(N) (S6 T2)** — the fingerprint used to
  pack every row's vector to build its signal, O(N*d) per call; it now
  derives the signal from `(n, dim, per-row (id(v), len(v)))`, O(N), and
  caches one slot. Measured on a 5000x64 pool: 8.91 ms cold vs 0.43 ms on a
  cache hit, about 21x. Strong references to the vectors are held, so
  `id()` cannot be recycled while the cache lives.
- **The MCP transport resolves the keyword-index knob once (S6 T3)** — the
  transport resolved the knob in two places; it now resolves once, at the
  retriever.
- **README synthesized from 413 lines to 54** — 53 264 bytes to 5 028 bytes
  (about 90% by bytes). It keeps the install path, quick start, the six
  tools, the CLI surface, configuration pointers, two benchmark numbers
  with their provenance, tests and license. The mermaid diagram, the
  repository layout, the per-command deep dives, the capability table and
  the performance-surface sections were removed; each removed topic has an
  authoritative home elsewhere (`src/capabilities.py`,
  `tools/settings/settings_bridge.py`, `src/rhizoma_cli.py`, `bench/`). One
  inherited inaccuracy was corrected in the same change: the README used to
  say semantic ranking ranks "the whole corpus", but the benchmark reorders
  the same candidate pool in every arm; it now says semantic re-ranking of
  the same candidate pool.

### Fixed

- **Standalone test holds and closes its seeding connection (S6 T6)** — the
  test seeded its store through a `LocalStore` it did not keep a reference
  to, so the garbage collector could finalize and close the connection
  between the baseline snapshot and the assertion, bumping the SQLite
  header change counter. It failed in isolation and passed inside the
  suite; it was pre-existing at v0.6.5. The test now holds and closes the
  seed explicitly.
- **Keyword-index transport docstrings corrected (S6 T5, S6 T7)** — the MCP
  transport bullet in the keyword-index transport docstring is corrected,
  and the stale keyword-index transport strings are fixed.

---

## [0.6.5] - 2026-12-22

The Big-O perf wave: the hot path stops doing full sorts and substring
scans — heapq partial selection, per-pool tag-slug precomputation, direct
keyword-index postings walks and O(h·T) whole-token set scoring in the
opt-in Engram bound — every default path byte-identical.

> **Highlight** — the Big-O wave: `find_related`/`_expand_candidate_pool`
> pick their top-k with `heapq` partial selection instead of full sorts,
> the opt-in indexed bound walks keyword-index postings directly, and the
> Engram bound scores with O(h·T) whole-token set lookups (45x scoring
> win); default paths byte-identical; suite 3672/273/0.

### Changed

- **heapq partial selection (S5 T1)** — top-k via `heapq.nlargest`/`nsmallest` with identical keys and tie-breaks
  (O(N log k) not O(N log N)), byte-identical.
- **O(h·T) token-set scoring in the Engram bound (S5 T2)** — set membership on precomputed token frozensets; arithmetic and
  ORDER BY unchanged; 45x win, byte-identical.
- **Direct keyword-index postings walk (S5 T3)** — walks the postings union (O(sum|postings|)) instead of a full ranked
  `index.search` per term (O(T·h log h)); byte-identical.

---

## [0.6.4] - 2026-12-22

The natural-corpus validation wave: a new bench measures the Engram bound
over the shipped natural corpus, and the decline gate it exposed as a
natural-query regression becomes O(1) — the bound no longer regresses.

> **Highlight** — the natural-corpus validation: the Engram bound's decline
> gate is now O(1) (precomputed ambiguity set) so it no longer regresses on
> natural queries (on p50 10.045ms <= off 10.431ms, 79/79 full-set equality
> stable across 4 runs) while whole-token queries stay ~31.9x faster; suite
> 3664/273/0.

### Fixed

- **O(1) substring-decline gate (S4 T4)** — the decline check is a single
  O(1) set-membership test against a build-time ambiguity set.

### Benchmarks

- **Natural-corpus bound bench (S4 T3)** — offline instrument: full-set
  equality over 679 natural observations, cold build, amortization.

### Docs

- **README suite count re-baselined** — the observed baseline is 3663 passed
  / 273 subtests at `main` @ `38579cf`.

---

## [0.6.3] - 2026-12-22

The external-audit response: the opt-in EngramSource indexed bound answers
the audit's two findings — it is now substring-safe and WAL-aware — and the
docs unify the suite baseline.

> **Highlight** — the external-audit response: the Engram bound is now
> substring-safe (partial-match semantics never change; whole-token queries
> keep the speedup, p50 24.74x) and WAL-aware (a committed write in `-wal`
> invalidates the cached index); the suite baseline is unified to 3656/273.

### Fixed

- **Substring-safe Engram bound (audit S1)** — the bound declines to the
  untouched SQL LIKE path whenever a query term is a proper substring of an
  indexed token; partial-match semantics never change, whole-token queries
  keep the speedup.
- **WAL-aware fingerprint (audit S2)** — the `-wal` file's stat (exists,
  `mtime_ns`, size) joins the main-file stat, so a committed write in the WAL
  invalidates the cached index.

### Tests

- **Audit regression pins** — 7 new tests in `tests/test_engram_bound.py` pin
  the substring decline gate, whole-token engagement and WAL
  commit/checkpoint invalidation; the suite observes **3663 passed / 273
  subtests / 0 failed**.

### Benchmarks

- **Engram-bound bench re-measured** — p50 24.74x after the audit hardening.

### Docs

- **Suite baseline unified to 3656/273** — the README Tests chain is re-based
  to 3656 passed / 273 subtests at `49383bc` (3608/3623 demoted to history);
  `RHIZOMA_ENGRAM_BOUND` added to the Configuration table; the CHANGELOG 0.6.2
  total corrected to 3656/273 and the 0.5.0–0.6.1 dates aligned with the
  git-attested tag dates.

---

## [0.6.2] - 2026-12-22

The S3 follow-up wave: the shipped keyword-index knob reaches the facade, the
test hygiene lands, and `EngramSource.candidates` gets its opt-in indexed
bound — every default path byte-identical.

> **Highlight** — the S3 wave: `ContextRetrieval` now resolves
> `RHIZOMA_KEYWORD_INDEX` on the `RHIZOMA_ANN` literal-1 rule, the test
> hygiene dedups the offline scrub list, and the opt-in EngramSource indexed
> bound measures p50 33.1x at N=20000 with byte-identical output.

### Added

- **`ContextRetrieval` resolves `RHIZOMA_KEYWORD_INDEX`** — the facade's
  default-constructed retriever now resolves the shipped knob through
  `rhizoma_core.resolve_keyword_index` on the `RHIZOMA_ANN` literal-1 rule:
  only the literal `1` (surrounding whitespace ignored) turns it on, unset
  stays off byte-identical, and an explicit `keyword_index` argument still
  wins over the environment.
- **Opt-in indexed bound for `EngramSource.candidates`** — behind
  `RHIZOMA_ENGRAM_BOUND` (default off, byte-identical), a local inverted
  index replaces the LIKE OR-join with the SQL's own scoring/order
  arithmetic; O(1) stat-fingerprint invalidation, and the decline rules fall
  back to the untouched LIKE path.

### Tests

- **Knob-parity pins for the facade** — `tests/test_knob_parity.py` pins the
  literal-1 rule, field-for-field agreement with `resolve_keyword_index` and
  `resolve_ann_settings`, the byte-identical unset default, and the explicit
  argument winning over the environment.
- **Test hygiene: scrub list deduped, transport tests decoupled** — the
  clean_env scrub list lives once in `tests/_offline_env.py`
  (`OFFLINE_RETRIEVER_ENV`); the keyword-index transport tests own a minimal
  deterministic corpus instead of importing the bench module; scrubbed sets
  byte-identical, full suite 3623 passed / 0 failed. The EngramSource bound
  adds 33 tests; the suite observes **3656 passed / 273 subtests / 0 failed**
  at `main` @ `49383bc` (the 3929 figure first written here was a
  passed+subtests summing error — pytest counts subtests separately).

### Benchmarks

- **Engram-bound bench** (`bench/engram_bound_bench.py`) — the opt-in bound
  measures p50 33.1x at N=20000 with byte-equality 20/20.

### Docs

- **README suite count re-baselined** — the observed baseline is 3608 passed
  / 273 subtests at `main` @ `3c22de6` (tag `v0.6.1`); the ontological-perf
  wave head demoted to history.

---

## [0.6.1] - 2026-12-22

The keyword-index transport release: the opt-in KeywordIndex bound shipped
with 0.6.0 now reaches the shipped surfaces — an env knob, the MCP retriever
wiring and the settings bridge — on the `RHIZOMA_ANN` pattern, with the
review's advisory cleanups folded in.

> **Highlight** — the keyword-index opt-in becomes a shipped-transport
> surface: `RHIZOMA_KEYWORD_INDEX` (settings `keywordIndex`) passes the
> resolved flag through the MCP retriever — literal-1 env knob, example ships
> null.

### Added

- **`RHIZOMA_KEYWORD_INDEX` / `keywordIndex` — the shipped-transport
  keyword-index opt-in** — the store-level KeywordIndex bound reaches the
  shipped surfaces on the `RHIZOMA_ANN` pattern: a literal-1 env knob, the
  MCP transport passing the resolved flag to the retriever, and a settings
  bridge mapping `keywordIndex` (`STRICT_SETTINGS` prints 1/0) with the
  example shipping null.

### Tests

- **Settings-contract pins extended in place** — 12 new tests pin the shipped
  keyword-index surface; none weakened; suite observed 3608 passed / 273
  subtests / 0 failed.

### Docs

- **Keyword-index docs aligned with the approved review** — the README perf
  heading now names the env/settings surface, the transport test file gains
  its trailing newline, and the SCHEMA `keywordIndex` entry moves to the end
  to match MAPPING's append-last discipline.

---

## [0.6.0] - 2026-12-22

The ontological-perf wave: the retrieval hot path keeps shrinking behind
opt-in flags — a bounded store-level candidate build, hoisted norms in the
remaining cosine loops, an explicit embedding-cache prewarm and an amortized
MCP retriever cache — every default path byte-identical.

> **Highlight** — the store-level candidate build gets an opt-in KeywordIndex
> bound with O(1) invalidation — measured 44–95x faster than the default scan
> at N=20000 with byte-identical output — and the MCP server stops re-paying
> index builds per call behind a process-level retriever cache.

### Added

- **Opt-in KeywordIndex bound for store-level candidate selection** — behind
  an opt-in `keyword_index` flag the candidate build bounds which rows get
  scored through the exact inverted index: the postings union per query term
  names the rows and the default scorer ranks them, byte-identical wherever
  the bound covers every match. O(1) invalidation — a write-time mutation
  counter for the in-memory adapters, a single-row write counter via
  `LocalStore.content_fingerprint` for the standalone store — so a search
  over an unchanged pool never re-enumerates or re-reads the rows.
- **`EmbeddingStore.prewarm` — the explicit cold-start prewarm** — evaluates
  the embedding cache for a caller's texts ahead of any query, paying the
  cold cost early; it is `vectors()` and nothing else (same content-hash
  keys, batched provider call and persist path), adds no state, and nothing
  in the retrieval path calls it.
- **Process-level MCP retriever cache** — the MCP transport built a fresh
  retriever per call, re-paying index builds and disk cache loads; a
  process-level cache keyed on (plan, environment snapshot), bounded FIFO at
  4 entries, amortizes them with a written invalidation story. No flag: the
  cache is automatic and the default path stays byte-identical.

### Changed

- **Hoisted norms in `find_related` and `_expand_candidate_pool`** — the
  cosine loops no longer recompute both norms per pair; a shared
  `_hoisted_cosine_pair` keeps the hoisted expression in one place and
  `find_related` scores through `_semantic_pool_scores`, byte-identical to
  the exact scan it replaced.
- **Opt-in ANN gate extended to `find_related`** — `RHIZOMA_ANN` now also
  covers the `find_related` corpus scan, with the same disclose-unmeasured-
  rows contract; default off stays byte-identical.

### Tests

- **Wave test coverage** — 19 differential and correctness tests for the
  candidate bound, 7 for the norm hoist and ANN extension, 6 for `prewarm`
  and 11 for the retriever cache; the full suite observed 3596 passed /
  272 subtests / 0 failed at the wave head.
- **Survivor coverage for the candidate store** — 6 tests pinning the
  availability passthrough, the compiled `min_trust` floor boundary and the
  indexed top-k boundary; the mutation score re-measured 9/12 -> 11/12
  (0.917, Wilson 0.646–0.985), with 434:7 documented as a genuine
  equivalent mutant (the `heapq.nsmallest` `n >= size` shortcut is the same
  stable sort as the else branch).

### Benchmarks

- **Candidate-bound bench** (`bench/candidate_bound_bench.py`) — durable
  instrument measuring the opt-in bound against the default scan: 44–95x
  faster on both arms (in-memory 44.7–51.0x, LocalStore 87.7–94.8x) at
  N=20000, with byte-equality on every query.
- **Prewarm bench slice** (`bench/prewarm_bench.py`) — offline stdlib-only
  slice for `EmbeddingStore.prewarm`; with a stub embedder the latency shape
  is cold ≈ prewarm ≫ warm (latency shape only).
- **Retriever-cache instrument** — index builds 10 -> 1 and ~5–10x on
  repeated queries after the process-level cache.

---

## [0.5.0] - 2026-12-22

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
