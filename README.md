# Rhizoma

*the root network that remembers* — semantic retrieval for agent memory: embeddings + rerank layered over the candidate lists you already have, with a zero-dependency keyword fallback that works with no API key.

Persistent memory infrastructure for AI agents, with semantic retrieval, structured knowledge management and Local-First execution.

[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![Zero required deps](https://img.shields.io/badge/deps-zero-green.svg)](pyproject.toml)
[![License: Apache 2.0-NC](https://img.shields.io/badge/License-Apache_2.0--NC-red.svg)](https://github.com/try-works/apachenc/blob/main/LICENSE)

- **Zero required dependencies** — `dependencies = []`; the keyword fallback is pure standard library.
- **Never fails hard** — no key, no network or a provider error degrades to keyword ranking and says so.
- **No vector database, no ANN index by default, no daemon** — the default path is a linear cosine scan over tens of thousands of memories, exact and fast enough; an opt-in pure-Python IVF ANN (`RHIZOMA_ANN=1`) ships with measured parity (see [Benchmarks](#benchmarks)).
- **Six tools, one contract** — retrieval, context packing and read-only memory curation, over a library, an MCP server, a Pi extension or a CLI.

## Positioning

Rhizoma keeps an agent's memories — episodes, gists, typed relations, contradictions and provenance — in a durable store, retrieves them through semantic scoring layered over keyword search, and curates them with read-only, structure-aware tools. It runs Local-First: the keyword path needs no API key and no network, embeddings and rerank can point at a loopback endpoint, and the optional local-only guard refuses anything else. It enhances what you already have and never replaces your memory store.

## Five-minute quick start (no API key)

Everything below runs with no API key and no network: the keyword path is fully covered, and every semantic piece is opt-in.

**1. Install the local suite.**

```bash
./install.sh               # install / clean reinstall (idempotent)
```

It installs the Pi / Gentle Shell extension copies, the `rhiz` CLI launcher and its legacy alias `jai-ctx` (both in `~/.local/bin`), and runs the local-first bootstrap: `rhiz init` when no settings file exists, then `rhiz doctor --no-probe`. The agent skills are local-only material under the git-ignored `.agents/` directory, so a clone from GitHub does not ship them: the installer installs skill copies only when they are present locally, and reports `skills installed: 0` when there are none.

**2. Write the local-first settings and check readiness.**

```bash
rhiz init                  # writes ~/.pi/agent/rhizoma.json, embed and rerank both on loopback
rhiz doctor --no-probe     # read-only readiness report, one JSON document on stdout
```

`rhiz init` refuses to overwrite an existing file without `--force` (exit 1, exact message) and writes atomically; `rhiz init --local-only` also writes the local-only guarantee into the file (`localOnly`), so the refusal survives later runs. `rhiz doctor` exits `0` when ready, `1` on a runtime or validation error — including the shipped local-only rejection when `RHIZOMA_LOCAL_ONLY` is on and a non-loopback endpoint is configured — and `2` on usage; `--no-probe` skips the network probe (every endpoint reports `reachable: null`). It never prints a credential.

**3. First search.**

```bash
rhiz search --query "deployment"             # keyword ranking: no API key, no network
rhiz search --query "deployment" --expand    # opt-in semantic candidate expansion, this invocation only
jai-ctx search --query "deployment"          # the same CLI under its legacy alias
```

**4. Reach it from an agent.** The Pi / Gentle Shell extension ([pi/rhizoma/README.md](pi/rhizoma/README.md)) registers the retrieval tools natively, or the stdio MCP server ([tools/README.md](tools/README.md)) publishes the six tools (see [The six tools](#the-six-tools)) — and only the ones the resolved configuration enables for the workspace it serves: per-scope `RHIZOMA_ENABLE_*` / `enable*` switches, a `.rhizoma.json` per workspace inherited up the tree, and a per-session `RHIZOMA_TOOL_DENY` (see [Capabilities and switches](#capabilities-and-switches)).

**5. Look at it.** `rhiz studio` serves a read-only local web UI over the stored data — loopback only, stdlib only, offline. It is a read-only memory inspector: it cannot edit memories, resolve contradictions, restore backups, modify relations or agent memory, and every write method (POST/PUT/DELETE/PATCH) is refused with 405. Its Context Inspector uses keyword matching over the stored text, not the full semantic pipeline, so it may not show the same context `build_context`/`smart_search` would produce. The Agent Network and System readouts are read-only over the stored data too: the Agent Network reports an explicit unavailable state when the stored rows carry no scope metadata, and the System readout never exposes environment variables or credentials.

Studio also serves read-only Gaia views (`/api/gaia/status`, `/api/gaia/review`, `/api/gaia/quarantine`, `/api/gaia/trace`, `/api/gaia/decisions`, `/api/gaia/comparison`) over the caretaker's real state — enabled by `--gaia-state-dir` or `--admin`, honest unavailable when Gaia never ran — and `/api/retrieval-explain`, which names the scoring evidence behind each retrieved memory and discloses that the explanation is keyword-only. An opt-in admin mode (`rhiz studio --admin`, with `--gaia-state-dir` / `--db` to point at the state dir and store) adds Gaia plan review/approval, quarantine restore and before/after comparison: a per-session random token is printed only to the local console (never stored, never re-served) and the client must send it in the `X-Rhizoma-Admin-Token` header; only two allowlisted POST routes exist (apply cure/reorder/purge; restore from quarantine), every other write is refused with 405, a wrong or missing token gets 403, and a Host/Origin loopback gate refuses non-loopback requests. Without `--admin`, the default read-only behaviour is unchanged.

## Capabilities and switches

Every capability is declared once (`src/capabilities.py`) and resolved once: environment beats workspace, workspace beats global. The workspace layer is `.rhizoma.json`, found by walking up from the workspace directory to the nearest one, so subdirectories inherit the rule; the global layer is the settings file chain (`~/.pi/agent/rhizoma.json`, then the legacy files). `rhiz capabilities` prints the resolved catalogue for one workspace as a machine envelope (`kind: rhizoma.capabilities`, contract fingerprint, per-capability `enabled` / `source` / `source_path`, denied tools, published tools) and never grants anything.

| Capability | Env variable | Settings key | Default | Turning it on |
| :--- | :--- | :--- | :--- | :--- |
| Candidate expansion | `RHIZOMA_CANDIDATE_EXPANSION` | `candidateExpansion` | **off** | `smart_search` and `rhiz search` merge a bounded corpus slice into the candidate pool before ranking; `rhiz search --expand` enables it for one invocation |
| Keyword index | `RHIZOMA_KEYWORD_INDEX` | `keywordIndex` | **off** | only the literal `1` turns it on (the `RHIZOMA_ANN` knob rule); the MCP transport and the settings bridge expose it, and `SmartRetrieval(keyword_index=True)` plus the store-level candidate adapters (`InMemoryCandidateStore`, `CallerCandidateStore`, `LocalStoreCandidateStore`) take the same flag to bound candidate selection through the index (see [Performance surfaces](#performance-surfaces-ontological-perf-wave)); derived state, rebuildable from the corpus |
| Parallel scoring | `RHIZOMA_PARALLEL_SCORING` (worker count) | — | **off** (sequential) | large candidate pools score through dynamically claimed chunks. Honest note: threads do not scale under the GIL (measured 1.00–1.11× at every pool size in `bench/parallel_scoring_bench.py`); the process arm crosses over at ~5 000 docs (2.6–2.7× at 60 000), and the core never wires the process executor |
| Model-backed placement planner | `RHIZOMA_MODEL_PLACEMENT` | `modelPlacement` | **off** | the optional small-model planner proposes placement plans; invalid, unavailable or slow output falls back to the deterministic planner |
| Output guardrail | `RHIZOMA_OUTPUT_GUARDRAIL` | `outputGuardrail` | **off** | the MCP server fences untrusted result text and records `guardrail` metadata; off keeps tool output byte-identical |
| Local-only guard | `RHIZOMA_LOCAL_ONLY` (legacy `JAI_CTX_LOCAL_ONLY`) | `localOnly` | **off** | truthy values require loopback embed/rerank endpoints and refuse anything else |
| Per-tool switches | `RHIZOMA_ENABLE_<TOOL>` (legacy `JAI_CTX_ENABLE_*` for the two that shipped with one) | `enableSmartSearch`, `enableFindRelated`, `enableBuildContext`, `enableProspectiveDue`, `enableTransactiveWhoKnows`, `enableSchemaDerive` | **on** (all six) | `false` hides the tool from `tools/list` **and** refuses it on call |
| Per-session narrowing | `RHIZOMA_TOOL_DENY` (comma-separated tool names) | — | unset | removes tools for this process only; never edits a stored rule |

## Standalone mode (no Engram)

Rhizoma's default path is Engram-compatible: `smart_search`, `find_related` and `build_context` resolve candidates from the Engram store at `~/.engram/engram.db`. Nothing here changes that default. Standalone mode is the supported alternative for running with no Engram, no API key and no network: the candidate path reads a local `LocalStore` instead, and local providers do the scoring.

**Persistence — a local `LocalStore`.** `src/local_store.py` is an opt-in SQLite `MemoryPort`: create-on-write, gated on `PRAGMA user_version`, never `enable_load_extension`. It stores observations in the same shape the Engram store does, so a seeded store is a real candidate pool; `LocalStore.observations()` reads every row back for the candidate path, read-only.

**The standalone candidate source.** Point `localStorePath` (settings key) / `RHIZOMA_LOCAL_STORE_PATH` (environment) at a `LocalStore` file and the MCP candidate path reads it instead of Engram. This is deliberately *not* a new entry in the candidate registry — the shipped registry stays exactly `{engram, memory, caller}` — it is a transport branch built for the standalone path only (`LocalStoreCandidateStore` in `tools/mcp/rhizoma_mcp.py`), scoring rows with the same term policy and `keyword_score` the SQL adapters reproduce.

**Local operation.** The `localOnly` guard (`RHIZOMA_LOCAL_ONLY`, settings key `localOnly`) requires loopback embed/rerank endpoints and refuses anything else, so no retrieval call leaves the machine. Keyword-only scoring needs no provider at all; local semantic scoring uses a loopback provider (`http://127.0.0.1`). `find_related` is semantic-only, so it resolves its pool from the `LocalStore` and degrades to an empty result — recorded, never swallowed — when no ranker is available.

**Configuring it.** `rhiz init --local-only` writes a coherent standalone-capable config: `localOnly: true`, loopback `embedBaseUrl` / `rerankBaseUrl`, and `localStorePath` pointing at the documented default `~/.local/share/rhizoma/store.sqlite3` (the store is created on its first write). Or set `localStorePath` / `RHIZOMA_LOCAL_STORE_PATH` in the settings file chain by hand.

**CLI standalone.** With `localOnly` / `localStorePath` set and no Engram present, `rhiz search`, `rhiz context`, `rhiz backup` and `rhiz restore` work against the `LocalStore` with the same behavior as the MCP standalone route: `--store PATH` points one invocation at a store, otherwise `localStorePath` resolves from the environment (`RHIZOMA_LOCAL_STORE_PATH`, which beats the settings chain) and then from the settings key. `rhiz doctor` gained a `local_store` section (whether `localStorePath` is configured, plus the store's version and stats) and an informational `settings_local_only` field: the effective local-only guard is the environment chain only — an explicit `RHIZOMA_LOCAL_ONLY=false` beats a settings `localOnly: true`, and the settings preset is reported informatively, never enforced against env-default endpoints. Honest differences that remain: the CLI's provider resolution is env-only (`RHIZOMA_*` and the legacy chain — no settings provider keys), and `find_related` on the CLI standalone route, without a ranker, returns an empty result with reason `keyword_provider` — a structural empty, not a degradation; only `local_store_unavailable` is recorded as a degradation.

**When it is not configured.** If Engram is unavailable and standalone is unconfigured (no `localStorePath`), the retrieval tools return a clear error naming the remedy — ensure Engram is running and `~/.engram/engram.db` is accessible, or seed a `LocalStore` and set `localStorePath` — never a silent empty. `tests/test_standalone_mode.py` pins this: a seeded `LocalStore` with standalone config, no `engram.db` and `localOnly` on returns results with no network; an unconfigured standalone with missing Engram fails loudly; `rhiz init --local-only` writes coherent keys; and the settings bridge round-trips `localStorePath`.

## Gaia — the memory caretaker

"Gaia" — symbolically Mother Earth — is the opt-in memory caretaker: an agent that reviews, cures, restores, purges and reorders memories. Nothing on a default path imports or runs it; a host that never calls `rhiz gaia` keeps today's behaviour byte for byte (`src/gaia.py`, spec `odd/tasks/gaia.md`).

**Opt-in provisioning with the agent of the turn.** `rhiz gaia provision` writes the caretaker's settings keys (`gaiaEnabled`, `gaiaStorePath`, `gaiaStateDir`, `gaiaBatchSize`, `gaiaMaxStateBytes`, `gaiaAgentModel`, `gaiaAgentBaseUrl`) into the settings file non-destructively: existing keys are preserved, every key passes the settings bridge before a byte is written, the write is atomic, and a credential is never written — there is no flag that carries one, and the agent's key stays in the environment (`RHIZOMA_GAIA_AGENT_API_KEY`, legacy `NAN_API_KEY`). `--dry-run` prints the intended changes without writing. Every operation that writes requires the approval (`gaiaEnabled: true`, or `RHIZOMA_GAIA_ENABLED=1` for one invocation); `status`, `trace` and `cron` do not.

The optional agent is the model of the turn: `gaiaAgentModel` / `gaiaAgentBaseUrl` (or the `RHIZOMA_GAIA_AGENT_*` environment variables) point the placement planner at any OpenAI-compatible endpoint. Under `localOnly` a non-loopback agent endpoint is refused — the caretaker falls back to its deterministic planner and the report says why, with no outbound call. With no agent configured, no key, or a refusal, the deterministic path runs: no API key, no network, byte-identical planner output.

**Manual launch and scheduling.** Every operation is one bounded invocation emitting one JSON document, with stable exit codes (0 success, 1 runtime/validation error, 2 usage):

```bash
rhiz gaia provision --agent-model qwen-local --agent-base-url http://127.0.0.1:8082/v1
rhiz gaia run    # one bounded incremental cycle over the store
rhiz gaia review # read-only findings; cure / reorder / purge / restore / expire likewise
rhiz gaia status # state, lock, caps and the observed footprint
rhiz gaia cron --print
```

`rhiz gaia cron --print` prints a crontab/kron-compatible line such as `*/30 * * * * /abs/rhiz gaia run --store /abs/store.sqlite3 --state-dir /abs/gaia --json` for whatever scheduler you use; the single-flight lock refuses an overlapping launch without corrupting state, and the CLI never modifies the user's crontab. No daemon is started by default: the repo contract stays "an explicit callable step the host schedules".

**The five operations and their reversibility.** `review` is the read-only findings pass (duplicates, contradiction candidates, low-retention candidates, metadata gaps) and never mutates the store; `cure` performs the safe deterministic cleanups (duplicate groups collapse by superseding the suppressed members, binding contradiction verdicts land in the invalidation sidecar), every pre-state in a bounded undo journal; `reorder` applies the placement plan through the JSONL ledger and is reversible through `revert_plan`; `purge` moves candidates to the quarantine with an optional pre-purge backup — never irreversible by default, and hard expiry only through the explicit `expire`; `restore` brings quarantined entries (and a backup file) back into the store, atomically and idempotently. Scope boundaries and the existing guards stay intact.

**Bounded incremental processing.** Each `run` is one bounded cycle (review → cure → reorder → purge) over at most `batch_size` items (default 50) and `max_actions_per_run` mutating actions (default 200), advancing a durable cursor — successive runs resume where the previous one stopped, "poco a poco" over every memory. Gaia keeps its own ephemeral per-run scratch (cleaned at run end, TTL-pruned when a run crashed) and a separate long-term bounded trace of its own actions (what it did previously, outcomes, undo references) — never a copy of the memories' full content.

**Hard disk caps.** Every Gaia artifact — the trace (rotated segments compacted into a bounded summary), the quarantine (TTL and byte cap), backups (retention), the undo journal, the ephemeral scratch, and the total state budget (`gaiaMaxStateBytes`, default 64 MiB) — has a hard configurable cap enforced by code: a run refuses to grow past its budget and reports the observed footprint instead of silently consuming disk, and idempotent re-runs do not duplicate state. `rhiz gaia status` reports the observed footprint, the counters, the caps and the lock.

No quality claims are made here: the caretaker composes the shipped deterministic building blocks (`dedup`, `contradiction`, `memory_retention`, `memory_placement`, `memory_backup`, `local_store`, `telemetry`); what it improves is measured by the store's own tools, not asserted.

## Why

Keyword search misses semantic connections: "proveedor inference" will not find "configurar modelo NaN", and when no word is shared there is no result at all. Rhizoma layers on top of keyword results, scores them semantically and re-ranks them — it enhances keyword search where it falls short.

| You ask | Keyword finds | With Rhizoma |
| :--- | :--- | :--- |
| "how do I wire up the credentials for the semantic service" | nothing — no word in common | the memory about setting `NAN_API_KEY` |
| "keep several lines of work alive without disturbing the checkout" | nothing | the memory about `git worktree` |
| "git worktree management" | already correct | still correct, with better neighbours |

Measured on a 79-query benchmark without the lexical class regressing — see [Benchmarks](#benchmarks).

## The six tools

| Tool | What it does |
| :--- | :--- |
| `smart_search` | reorders your candidates (or reads the memory store's pool) with semantic scoring, rerank and fusion; each result carries scores, a `tier` (`smart`/`soft`/`weak`/`keyword`) and a `degraded_reason` when the semantic provider was lost |
| `find_related` | memories related to one observation, sorted by semantic closeness; given only an `obs_id` it resolves the observation and its pool itself |
| `build_context` | the same retrieval packed into one strict `max_tokens` budget: relevance-ordered, deduplicated, with `tokens_used` and `dropped` |
| `prospective_due` | read-only query over prospective intentions: which are due at an injected `now`, which an event triggers, which are pending/upcoming |
| `transactive_who_knows` | ranked "who knows about X" over caller-curated records; read-only, never authorises across scope boundaries |
| `schema_derive` | deterministic episode → gist-schema extraction with coverage and compression measurable |

The first three are the retrieval surface; the last three are pure read-only memory-OS curation tools, always published. All six accept an opt-in `scope` mapping (`kind`, `project`, `user`, `agent`, `visibility`, `min_trust`, `since`, `until`) that filters candidates without rewriting them.

## Install

The primary install is one command from GitHub — clone the repo and run the idempotent installer:

```bash
git clone https://github.com/Javi3Code/jai_rhizoma.git && cd jai_rhizoma && ./install.sh
```

That installs the `rhiz` CLI (legacy alias `jai-ctx`), the Pi / Gentle Shell extension, and the local-first bootstrap. The agent skills are local-only material under the git-ignored `.agents/` directory — a GitHub clone does not ship them (see [the quick start](#five-minute-quick-start-no-api-key)) — so the installer installs skill copies only when they are present locally, and reports honestly when there are none. The `--dry-run` / `--uninstall` variants and the pip / library-only details are below.

```bash
pip install -e .              # core library — the keyword fallback needs nothing else
pip install -e ".[nan]"       # optional: the openai SDK, only for OpenAIProvider
pip install -e ".[dev]"       # optional: pytest, to run the suite
```

`./install.sh` variants:

```bash
./install.sh               # install / clean reinstall
./install.sh --dry-run     # show what would change, touch nothing
./install.sh --uninstall   # remove the installed copies; keeps your settings
```

A fresh plugin install ships an embeddings preset pointed at a local OpenAI-compatible server (see [pi/rhizoma/README.md](pi/rhizoma/README.md)); any OpenAI-compatible endpoint works, and either capability — embeddings or rerank — can point anywhere independently.

## Quick start (library)

```python
from rhizoma_core import SmartRetrieval

retriever = SmartRetrieval()   # semantic if an embed credential is set, else keyword — no network on construction

# 1. Rank candidates you already have (from your memory store or anywhere else).
results = retriever.smart_search(
    "como configurar modelo NaN",
    keyword_results=my_candidates,
    top_k=10,
)
for r in results:
    print(r["tier"], round(r["hybrid_score"], 3), r["title"])

# 2. Discover memories related to one you are reading.
related = retriever.find_related(42, content=obs["content"], top_k=5)
```

Nothing raises at call time: every failure mode degrades to a documented outcome (see [Graceful degradation](#graceful-degradation)). Configuration errors fail fast on purpose (`ValueError` naming what to fix).

## CLI

`rhiz` (legacy alias `jai-ctx`) is the product CLI over the shipped modules — stdlib only, one stable JSON document on stdout, no credential ever printed:

| Command | What it does |
| :--- | :--- |
| `rhiz search` / `rhiz context` | rank the wiki's notes through the retrieval facade (keyword path needs no API key); `rhiz search --expand` enables the opt-in candidate expansion for one invocation |
| `rhiz search --batch` | batch read: one JSON request per line on stdin, one JSONL result line per request on stdout — one process for many queries, with per-line error isolation |
| `rhiz remember` | write a validated memory to the local store: secret-filtered before the write, journaled for reversibility (`--undo` reverses the most recent journaled write); offline, no API key |
| `rhiz migrate` | ingest an external memory export (plain JSON / Markdown notes / generic memory JSON) through the deterministic adapter layer into the local store — validated, secret-filtered, undo-journaled, landed in one transaction |
| `rhiz export-view` | emit a `rhizoma-view/1` memory-graph document (optionally `--html PATH`, a self-contained static HTML view) |
| `rhiz backup` / `rhiz restore` | deterministic, checksum-verified memory bundles |
| `rhiz cache stats\|verify\|compact\|reset` | embedding-cache maintenance |
| `rhiz envelope merge` | merge two portable memory envelopes |
| `rhiz doctor` | read-only local-first readiness report |
| `rhiz init` | write a local-first settings file; `--local-only` writes the local-only guarantee into it |
| `rhiz capabilities` | machine-readable capability catalogue for one workspace |
| `rhiz gaia` | the opt-in memory caretaker: `provision` approves it and writes its settings keys, `run`/`review`/`cure`/`reorder`/`purge`/`restore`/`expire` maintain the store in bounded incremental cycles, `status`/`trace` report it, `cron --print` prints a crontab/kron line (never installs it) |
| `rhiz studio` | serve the read-only local web UI over stored data (loopback only, stdlib only, offline, GET only; read-only inspector — no edits, restores or relation changes; `--port`, default 8765); opt-in admin mode `--admin` (with `--gaia-state-dir` / `--db`) adds Gaia review/approval, quarantine restore and before/after behind a console-only session token (`X-Rhizoma-Admin-Token`), plus read-only Gaia views and `/api/retrieval-explain` (keyword-only disclosure) |

**`rhiz remember` — the agent-facing write.** The first WRITE path in the `rhiz` CLI: a validated memory write for unattended agents, offline by construction — it travels the store's own validated upsert against a `LocalStore`, with no provider, no key and no network. `--type` is required and must be one of the shipped functional memory levels (`working`, `short_term`, `long_term`, `knowledge`, `episodic`, `relational`); `--provenance` and `--scope` (the same JSON scope shape `search --scope` filters with) default from the environment — the project from `RHIZOMA_WORKSPACE` else the working directory's name, provenance `rhiz-cli:<project>`, scope `{"project": <project>}` — and when no project can be derived, `--scope` becomes required. The content comes from the positional argument, `--content` or piped stdin: exactly one source, never two. Before anything is written, the content, the provenance and the scope pass a stdlib secret filter: any match refuses the whole write, naming only the pattern categories, never a matched fragment. Known limits, stated so they are not mistaken for coverage: a code-like assignment (`API_KEY = os.environ[...]`) is refused as a credential assignment, and a high-entropy string that is not a known credential shape passes. Every write lands in an append-only undo journal beside the store (`<store>.undo.jsonl`, the Gaia undo line shape) carrying the full inverse payload, and `rhiz remember --undo` makes it executable: it undoes the most recent journaled write — the inverse of an update is a write of the journaled prior row back, the inverse of a new key a per-key delete through `LocalStore.delete` — and the undo is itself journaled (kind `remember-undo`, before/after swapped against the entry it undoes), so the undo is itself reversible. An empty journal is an honest no-op (exit 0, `undone: false`); `--undo` is mutually exclusive with every write argument (positional content, `--content`, `--type`, `--provenance`, `--scope`, `--id`) — combining them is a usage error (exit 2), never a silent ignore — and the report never echoes content. Offline like the write itself: LocalStore only, no provider, no key, no network.

**`rhiz migrate` — the deterministic migration layer.** Ingests memories from other systems: it reads an external export file (plain JSON, Markdown notes or generic memory JSON), maps every record through the deterministic, stdlib-only adapter layer (`src/memory_migration.py`) into canonical `Observation`/LocalStore rows — collapsing near-duplicates through `dedup.find_duplicates` and invalidating, never deleting, superseded records — then writes through the same validated remember path as `rhiz remember`: secret-filtered before the write, journaled in the undo journal, into a version-1 store. The whole export is collected and written in a single `LocalStore.write_batch` transaction, so a large export lands in exactly one commit; an import manifest is registered as a versioned sidecar kind (`src/memory_backup.py`). Offline like the rest of the write path: no provider, no key, no network.

**`rhiz search --batch` — the batch read.** One process for many queries, so an unattended agent never pays a process startup per query. Input is JSONL on stdin, one `{"query": ...}` per line with optional `top_k`/`scope`; output is JSONL on stdout, one `{"query", "results"}` line per request in input order — the exact single-query result shape — or `{"line": n, "error": ...}` (credential-redacted) for a malformed or failing line, and the batch continues. `--batch` is mutually exclusive with `--query` (exit 2); `--top-k`/`--scope` act as batch-wide defaults for lines that omit them. Empty stdin is a valid empty batch (exit 0, no output); a tty stdin is a usage error (exit 2). Offline: the same keyword fallback path as single-query, no API key needed.

Exit codes: `0` success (JSON on stdout) · `1` runtime or validation error · `2` usage (argparse refusals).

## How it fits together

```mermaid
flowchart LR
    Q([query]) --> SS{smart_search}
    SS -->|candidates passed in| CAND[your candidates]
    SS -->|nothing passed in| DB[(memory store<br/>read-only)]
    DB --> CAND
    CAND --> STORE[EmbeddingStore<br/>content-hash cache]
    STORE --> COS[cosine query vs docs]
    STORE --> RRK[rerank top-N]
    COS --> FUSE[Fusion<br/>weighted · rrf · gated]
    RRK --> FUSE
    FUSE --> TIER[Tiering<br/>per-query z-score + margin]
    TIER --> OUT([ranked results])

    subgraph fallback [never fails]
        KW[KeywordProvider<br/>pure stdlib, 0.1 ms]
    end
    SS -.->|no key, no network,<br/>or any provider error| KW
    KW --> OUT
```

The small composable pieces, each independently testable:

| Piece | File | Role |
| :--- | :--- | :--- |
| `SmartRetrieval` | `src/rhizoma_core.py` | public API; wires the pieces below |
| `Provider` | `src/providers.py` | `embed()` / `rerank()` / `is_available()`; NaN, Keyword, OpenAI |
| `EmbeddingStore` / `RerankStore` | `src/stores.py` | content-hash caches; a warm store never re-embeds or re-reranks |
| `Fusion` | `src/fusion.py` | `WeightedFusion` (default), `RRFFusion`, `GatedFusion` |
| Tiering | `src/tiering.py` | `smart`/`soft`/`weak` from the per-query score distribution |
| `CandidateStore` | `src/candidate_store.py` | the candidate-source seam: `engram`, `memory`, `caller` |
| `EngramSource` | `src/sources.py` | read-only access to the Engram store |
| `ContextRetrieval` | `src/rhizoma.py` | facade with `RHIZOMA_MODE=read` (default, writes nothing) / `full` |
| `ContextBuilder` | `src/context_builder.py` | token-budgeted context assembly |
| MCP server | `tools/mcp/rhizoma_mcp.py` | stdio server exposing the six tools |
| CLI | `src/rhizoma_cli.py` | the `rhiz` console script |
| Memory view | `src/memory_view_export.py` + `gpui-memory-view/` | `rhizoma-view/1` exporter and the Rust GPUI crate |

Opt-in, stdlib-only extensions sit on the same seams and are inert by default: semantic dedup (`src/dedup.py`), bi-temporal contradiction invalidation (`src/contradiction.py`), memory relations (`src/memory_graph.py`), per-query routing (`src/gating.py`), late-interaction MaxSim (`src/late_interaction.py`), an exact keyword index (`src/keyword_index.py`), a durable memory lifecycle (`src/memory_manager.py`, `src/memory_reflection.py`), scope enforcement (`src/memory_scope_guard.py`), portable envelopes (`src/memory_envelope.py`), deterministic memory migration (`src/memory_migration.py`), backup/restore (`src/memory_backup.py`) and local persistence (`src/local_store.py`).

## Opt-in pieces

Five shipped pieces that are inert by default — a host that never configures them keeps today's behaviour byte for byte:

**Local persistence (`LocalStore`).** `src/local_store.py` is an opt-in local `MemoryPort` persistence adapter on stdlib `sqlite3`, no dependency: `LocalStore(path, *, name="local", clock=None)` with `read` / `write` / `vector` / `metadata` / `stats` / `verify` / `compact` / `backup` / `restore` / `reset` / `close`. The store file is versioned (`PRAGMA user_version`; supported versions {1, 2} — an unknown version refuses loudly before any report), vectors are float32 little-endian blobs by default, and the store is registered only through `memory_stack.register_adapter("local", store)` — never by default. The opt-in `quantize_vectors` / `compress_content` storage formats and the v2 migration are in [Performance surfaces](#performance-surfaces-perf-040-wave). Engram stays the system of record for every non-opting host. Memories from other systems migrate in through the same store: `rhiz migrate` applies the deterministic adapter layer (`src/memory_migration.py`) and lands the export in one transaction (see [CLI](#cli)).

**Structure-aware compaction (`compact_context`).** `src/context_compaction.py` ships two documented modes: `mode="deterministic"` is the shipped budget packing (byte-identical to `build_context`'s packing), and `mode="structure_aware"` compacts only the declared compactable kinds (episodes → gists through the shipped `memory_schema.derive_schemas`), never touches pinned or canonical records, and records what it dropped, summarised or retracted with its provenance. Intelligence (a model) stays optional; the structure standard is the default path.

**Memory placement planner.** `src/memory_placement.py` decides, per record, its destination and form — layer, store, format (episode, gist, wiki, typed relation) and action (keep, promote, merge, supersede, evict) — through deterministic procedures the repository owns: `plan_placement`, `validate_plan`, `apply_plan`, `revert_plan`, with ledgered provenance and reversible application. `src/memory_placement_model.py` adds the optional model-backed path behind `RHIZOMA_MODEL_PLACEMENT` / `modelPlacement`: `plan_placement_with_model` / `plan_placement_auto` / `openai_compatible_complete`, where model output is validated as a typed plan and falls back to the deterministic planner when invalid, unavailable or slow. No new user-facing tool: its effects show as placement quality and in the ledger.

**MCP output guardrail.** `src/mcp_guardrail.py` is a stdlib regex guardrail over the MCP surface's untrusted text: six rules (`instruction_override`, `role_marker`, `exfiltration`, `control_chars`, `credential`, `fence_breakout`), three sanitize modes (`flag` / `wrap` / `strip`), fenced in the documented delimiters `<<RHIZOMA-UNTRUSTED>> … <<RHIZOMA-UNTRUSTED-END>>`. Opt-in via `RHIZOMA_OUTPUT_GUARDRAIL` / `outputGuardrail`; with the capability off the MCP tool output is byte-identical to before.

**Memory caretaker (`gaia`).** `src/gaia.py` is the opt-in symbolic caretaker (Mother Earth): review / cure / reorder / purge / restore over the building blocks above, bounded incremental cycles with a durable cursor, its own ephemeral scratch and bounded long-term trace, hard disk caps on every artifact, a single-flight lock, and an optional injected model hook with a deterministic fallback that respects `localOnly`. It is explicit maintenance only: nothing on a default path imports or runs it; `rhiz gaia` (CLI) is its operational surface and Studio's opt-in admin mode its approval view. See [Gaia — the memory caretaker](#gaia-the-memory-caretaker).

## Performance surfaces (perf-040 wave)

The perf-040 wave shipped four optimization surfaces and two measured opt-in layers. Every default stays byte-identical: a host that never opts in keeps today's behaviour byte for byte.

**Hot-loop norm hoisting (default-on, no flag).** The cosine hot loop pre-normalizes vectors at insert and caches the query norm once per query instead of recomputing norms per pair; scores are byte-identical to the per-pair recomputation it replaced, pinned by a differential test. The ontological-perf wave extended the same hoisted expression to `find_related` and `_expand_candidate_pool` through a shared `_hoisted_cosine_pair`, byte-identical and pinned by differential tests.

**Binary embedding cache (opt-in).** `RHIZOMA_EMBEDDING_BINARY=1` (or `binary=True` on the store) writes the embedding cache as binary float32 (magic `RHZM`) instead of JSON; the shipped JSON reader keeps reading old caches, and the binary round-trip is float32-exact.

**LocalStore storage formats (opt-in).** `LocalStore(path, quantize_vectors=True)` stores vectors as int8 (worst-case error half a grid step) and `compress_content=True` compresses content with zlib (magic `RZC1`); either flag stamps the store at `OPTIMIZED_SCHEMA_VERSION = 2` (supported versions {1, 2}), migrated in place on a writable open. The studio and CLI version gates accept both supported versions, and studio decodes v2 content and vectors.

**Deterministic `#tag` query facets.** A `#tag` token is a single whitespace-delimited word, slug-normalized, and several tokens AND-combine; the filter runs against the derived `tags(tag, key)` facet table before ranking, so the semantic scan only touches the tagged subset. It works in the core, the CLI standalone route and the MCP standalone route.

**Opt-in ANN index.** `RHIZOMA_ANN=1` — only the literal `1` turns it on — swaps the exact scan for a pure-Python IVF index; `RHIZOMA_ANN_NPROBE`, `RHIZOMA_ANN_K` and `RHIZOMA_ANN_MIN_POOL` (default 64) tune the probe. The gate now also covers the `find_related` corpus scan, with the same disclose-unmeasured-rows contract. Default OFF is byte-identical; the measured parity (nprobe=8: 5.9–16.8× at recall 1.0000, own-scenario) is in [Benchmarks](#benchmarks) and the local-only record `docs/benchmark.md` §40.

**Wiki/graph layer (opt-in).** The `[[wikilinks]]`/backlinks layer stays opt-in through the graph/relationships surface; its measured own-scenario value (old-info recovery 1.000 vs 0.000) and honest caveats (no query-intent awareness, keyword path only) are in [Benchmarks](#benchmarks) and the local-only record `docs/benchmark.md` §39.

## Performance surfaces (ontological-perf wave)

The ontological-perf wave added three surfaces on the same seams; every default stays byte-identical: a host that never opts in keeps today's behaviour byte for byte.

**Opt-in KeywordIndex candidate bound (constructor flag or env/settings opt-in).** The store-level candidate adapters (`InMemoryCandidateStore`, `CallerCandidateStore`, `LocalStoreCandidateStore`) take `keyword_index=True`: the build bounds which rows get scored through the exact inverted index — the postings union per query term names the rows, the default scorer ranks them — and O(1) invalidation (a write-time mutation counter; `LocalStore.content_fingerprint` for the standalone store) means a search over an unchanged pool never re-enumerates the rows. Measured 44–95x faster than the default scan on both arms at N=20000 (`bench/candidate_bound_bench.py`), with byte-identical output wherever the bound covers every match. The retriever-level opt-in is now a shipped-transport surface too: `RHIZOMA_KEYWORD_INDEX=1` (only the literal `1`, the `RHIZOMA_ANN` knob rule) or the settings key `keywordIndex` engages it through the MCP transport, and default off stays byte-identical.

**`EmbeddingStore.prewarm` (explicit call).** Evaluates the embedding cache for a caller's texts ahead of any query, paying the cold cost early (measured find_related cold-start of 6.6–18.9 s for a 20-document corpus); it is `vectors()` and nothing else — same content-hash keys, batched provider call and persist path, no new state — and nothing in the retrieval path calls it. Offline stdlib-only bench slice: [`bench/prewarm_bench.py`](bench/prewarm_bench.py).

**Process-level MCP retriever cache (automatic, no flag).** The MCP server built a fresh retriever per call, re-paying index builds and disk cache loads; a process-level cache keyed on (plan, environment snapshot), bounded FIFO at 4 entries, amortizes them with a written invalidation story — index builds 10 → 1 and ~5–10x on repeated queries.

## Configuration

Provider-neutral names are `RHIZOMA_*`; the legacy `JAI_CTX_*` and `NAN_*` names keep working field by field, and an explicit `RHIZOMA_*` wins. Resolution order: constructor argument → `RHIZOMA_*` → `JAI_CTX_*` → `NAN_*` → default. Blank means "not set". Credentials never live in a settings file — only in the environment.

| Setting | Env variable | Default |
| :--- | :--- | :--- |
| embed endpoint | `RHIZOMA_EMBED_BASE_URL` | `https://api.nan.builders/v1` |
| embed credential | `RHIZOMA_EMBED_API_KEY` | unset → keyword fallback |
| embed model | `RHIZOMA_EMBED_MODEL` | `qwen3-embedding` |
| rerank endpoint | `RHIZOMA_RERANK_BASE_URL` | `https://api.nan.builders/v1` |
| rerank credential | `RHIZOMA_RERANK_API_KEY` | unset |
| rerank model | `RHIZOMA_RERANK_MODEL` | `rerank` |
| provider | `RHIZOMA_PROVIDER` | `auto` (`auto` / `nan` / `keyword` / `openai`) |
| fusion strategy | `NAN_STRATEGY` | `weighted` (`weighted` / `rrf` / `gated` / `keyword`) |
| timeout / retries | `RHIZOMA_TIMEOUT` / `RHIZOMA_MAX_RETRIES` | `30` s / `2` |
| embedding cache | `NAN_CACHE_PATH` | `~/.engram/smart-retrieval/embeddings.json` (`-`/`off` = memory only) |
| embedding cache format | `RHIZOMA_EMBEDDING_BINARY` | off; `1` stores binary float32 (magic `RHZM`) instead of JSON |
| ANN index | `RHIZOMA_ANN` (+ `RHIZOMA_ANN_NPROBE` / `RHIZOMA_ANN_K` / `RHIZOMA_ANN_MIN_POOL`) | off; only the literal `1` turns it on; min pool defaults to 64 |
| Engram indexed bound | `RHIZOMA_ENGRAM_BOUND` | off; only the literal `1` turns it on; `EngramSource.candidates` answers through a prebuilt inverted index with the SQL's own scoring/order arithmetic and O(1) stat-fingerprint invalidation, declining to the shipped LIKE OR-join when the query is not representable |
| memory store | `NAN_ENGRAM_DB` | `~/.engram/engram.db` (always read-only) |
| local-only guard | `RHIZOMA_LOCAL_ONLY` | off; truthy values require loopback endpoints |
| gaia caretaker | `RHIZOMA_GAIA_*` (settings keys `gaia*`) | off; opt-in via `rhiz gaia provision` (see [Gaia — the memory caretaker](#gaia-the-memory-caretaker)) |

Embeddings and rerank resolve independently, so one can run on a local server while the other stays remote:

```bash
export RHIZOMA_EMBED_BASE_URL="http://127.0.0.1:8082/v1"
export RHIZOMA_EMBED_MODEL="Qwen3-Embedding-8B-4bit-DWQ"
export RHIZOMA_EMBED_API_KEY="<whatever key your local server expects>"
```

Tool loading and context mode (settings file `~/.pi/agent/rhizoma.json`, env override `RHIZOMA_SETTINGS`): the per-tool `enable*` switches are declared in [Capabilities and switches](#capabilities-and-switches); `rhizomaMode` (`RHIZOMA_MODE`, default `read`) decides writes — `read` writes nothing, `full` writes only its own wiki and provenance sidecars.

The full variable list, the plugin settings schema and the validation rules are in [tools/README.md](tools/README.md) and [pi/rhizoma/README.md](pi/rhizoma/README.md).

## Graceful degradation

| Situation | `smart_search` | `find_related` |
| :--- | :--- | :--- |
| semantic provider available | candidates reordered by fusion, tiers from the score distribution | related memories with similarity |
| no credential / provider unreachable | keyword order, `tier="keyword"`, `degraded_reason="no_semantic_provider"`, no network | `[]` — semantic-only, deferred, no error |
| provider errors / 429 after retries | keyword order plus `degraded_reason`; the result contract still holds | `[]` plus `degraded_reason="provider_error"` |
| no candidates / no content | `[]` | `[]` — an empty result, never an error |
| memory store unavailable or unreadable | an actionable error string | `[]` plus `degraded_reason="engram_unavailable"` |

Getting keyword results because no semantic provider could be reached is a **degradation and says so**; asking for them on purpose (`RHIZOMA_PROVIDER=keyword`) is a choice and is not marked degraded. `RHIZOMA_STRICT=1` turns the degraded rows into errors, so an arm that never ranked cannot be recorded as a result.

## Benchmarks

Measured, not claimed. [`bench/`](bench/README.md) is the in-repo lab: a 70-observation corpus, 79 queries (25 lexical / 25 paraphrase / 25 conceptual + 4 judged scenarios), every arm ranking the same candidate pool. The published record is [bench/results/latest.md](bench/results/latest.md):

| Route | recall@1 | recall@5 | recall@10 | MRR@10 | nDCG@5 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `keyword` — stdlib fallback | 0.430 | 0.570 | 0.601 | 0.580 | 0.541 |
| `engram` — the store's own FTS5 | 0.443 | 0.595 | 0.646 | 0.611 | 0.565 |
| `engram+vectors` — store recall, embeddings re-rank | 0.456 | 0.601 | 0.665 | 0.618 | 0.574 |
| `engram+pipeline` — store recall, full pipeline | 0.506 | 0.635 | 0.660 | 0.669 | 0.616 |
| `semantic` — embeddings rank the whole corpus | 0.665 | 0.873 | 0.937 | 0.874 | 0.824 |

The first stage puts at least one relevant memory in its top 40 for 72% of queries — any reranker stacked on top inherits that ceiling. Fusion strategies are measured in [bench/results/fusion_comparison.md](bench/results/fusion_comparison.md); the lab's operating rules are in [bench/README.md](bench/README.md).

Beyond retrieval over a fixed corpus, the lab ships a long-horizon instrument: [`bench/agent_sim_eval.py`](bench/agent_sim_eval.py) simulates five agents over thirty simulated days — stale facts, contradictions, identity changes, pending intents and context-limit pressure — and measures the shipped memory components on its own seeded scenario; own-scenario numbers only, no comparative claim against any external benchmark.

The audit-v020 wave adds two more own-scenario instruments:

- [`bench/local_perf_bench.py`](bench/local_perf_bench.py) — local-first performance (S1/S8): its own scenario at 10 000 / 100 000 memories, cold and warm cache p50/p95, peak RSS, CPU, Gaia consolidation time and EmbeddingStore hit/miss counters. The offline keyword arm is the default; the optional loopback `--embed-url` / `--rerank-url` arm is measured through the shipped provider with a strict retriever (a dead endpoint exits 1 and is never relabelled) and a disclosed stub rerank. Official run (offline keyword arm, exit 0, 27.5 s, `2026-12-20T18:37:46+0100`): 10k cold p50 52.425 / p95 56.139 ms, warm p50 52.019 / p95 58.387 ms, peak RSS 66.2 / 67.2 MB, CPU 1.06 s, Gaia 0.35 / 0.45 s; 100k cold p50 524.154 / p95 544.033 ms, warm p50 512.480 / p95 517.330 ms, peak RSS 285.2 MB, CPU 10.61 / 10.39 s, Gaia 0.81 / 0.95 s — linear scaling, sub-second p95 at 100k on the offline keyword path. The semantic arm was first measured on a loopback fake server in tests (203 misses cold → 1003 hits warm, 0 new misses) and has since been measured against the host's real local server (`http://127.0.0.1:8082/v1`, omlx-client; own-scenario, host-measured, 20 queries, seed 42, top_k 10, rerank stubbed — no local rerank model, `/v1/rerank` returns 405): 10k `Qwen3-Embedding-8B-4bit-DWQ` warm p50 2295.3 / p95 2878.8 ms, peak RSS 1751 MB, Gaia 0.49/0.55 s; 10k `Qwen3-Embedding-0.6B-4bit-DWQ` warm p50 626.0 / p95 640.0 ms, peak RSS 522 MB, Gaia 0.41/0.49 s; 100k 0.6B warm p50 6147.7 / p95 6394.5 ms, peak RSS 4720 MB, Gaia 1.68/1.85 s. Cold p95/mean is dominated by the lazy fill of the embedding cache inside the query loop, not steady-state per-query latency. Honest verdict: warm latency is the pure-Python exact scan over all candidate vectors (~0.63 s/query at 10k 0.6B, ~2.3 s at 10k 8B, ~6.15 s at 100k 0.6B), so the local semantic path is **not interactive** for frequent agent context retrieval at 10k+ without a vector index/ANN (the audit's S8 concern — an owned limit, no quality or speed claim beyond these numbers); 100k with the 8B model was not run and stays open. A 10k hybrid run was also measured — local 8B embeddings + explicit remote NaN rerank opt-in (`--allow-remote-rerank`, credential from the `NAN_API_KEY` env, never serialized; own-scenario, host-measured, exit 0, 6m11s): cold p50 4009.7 / p95 236 713.4 ms, warm p50 2815.9 / p95 3010.0 ms, peak RSS 1746/1750 MB, Gaia 0.67/0.65 s — the remote rerank adds roughly ~0.5 s to the warm per-query p50 vs the stubbed 10k 8B run (observed delta 520.6 ms between two runs, not an isolated rerank latency measurement), and with the remote rerank the run is **not fully local-first** (explicit opt-in, disclosed). Full tables, the `TimeoutError` shared-server caveat and the activation evidence in `docs/benchmark.md` §38.1.1.
- [`bench/gaia_eval.py`](bench/gaia_eval.py) — Gaia 30-day validation (S2): its own seeded scenario over 30 memory cycles. Full run: `duplicates_removed` 4, `contradictions_detected` 3, `obsolete_retired` 7, `false_positives` 0, `restores_needed` 1 (a revive item), `important_info_lost` 0, consolidation 0.35–0.37 s total across 30 cycles, footprint 169165 / 8388608 bytes (within budget). The real 30-day production run on real memories stays open.

Both are own-scenario measurements with their limits recorded in the local-only (git-ignored) `docs/benchmark.md` §38; neither moves a published corpus figure.

The perf-040 wave adds two more own-scenario measurements, recorded in the local-only (git-ignored) `docs/benchmark.md` §39–§40; neither moves a published corpus figure:

- Opt-in IVF ANN parity ([`bench/ann_parity_bench.py`](bench/ann_parity_bench.py)): at nprobe=8 the ANN path is 5.9–16.8× faster than the exact scan at recall@10 1.0000 across 2k–16k memories (own-scenario clustered synthetic workload, dim 64, seed 20250401); nprobe=1 trades up to 1.3% recall@10 at 8k for 44–60×; the cold-pool build cost is disclosed (1.8 / 22.6 / 79.7 s at 2k / 8k / 16k). Every speedup is paired with its recall; no quality claim beyond these measured numbers.
- Wiki/graph-layer value ([`bench/wiki_value_eval.py`](bench/wiki_value_eval.py)): the graph hop recovers 1.000 of the old-information queries the baseline recovers 0.000 of, with no regression on current retrieval and ~0.02 ms p50 hop cost. Honest caveats: own-scenario keyword-path measurement only, and the hop has no query-intent awareness — it appends superseded notes to current queries (12/12 observed) — which is why the layer stays opt-in.

![Retrieval ablation](bench/results/ablation.svg)

## Tests

```bash
python -m pytest                    # full suite: tests/, tools/ and bench/; no API key needed
```

The suite runs with no `NAN_API_KEY` set — the keyword path is fully covered — and packaging is pinned by test (`tests/test_packaging.py` asserts `dependencies = []`). Observed at the closure run of the perf-040 wave (merged to main @ `5178145`): **3513 passed, 272 subtests** (`.venv/bin/python -m pytest -o addopts= -q`, exit 0); 3513 = the previous 3431 + 82 new tests (8 perf norm-cache + 17 perf storage + 8 schema-version gate + 5 studio v2 decode + 21 perf tags, incl. the canonical-tag pin + 5 mcp tags + 12 ann index + 6 wiki value eval). The ontological-perf wave head (`feat/ontological-perf` @ `993de1a`) observed 3596 passed, 272 subtests (exit 0), since demoted to history; the v0.6.1 head (`main` @ `3c22de6`, tag `v0.6.1`) observed 3608 passed, 273 subtests (exit 0), since demoted to history; the v0.6.2 head (`main` @ `49383bc`, tag `v0.6.2`) observed 3656 passed, 273 subtests (exit 0), since demoted to history; 3656 = 3608 + 15 test-hygiene tests (`01444d1`, suite 3623 at that step) + 33 EngramSource-bound tests (`8b1b7f6`); the current head (`main` @ `38579cf`, tag `v0.6.3`) observed **3663 passed, 273 subtests, 0 failed** (exit 0); 3663 = 3656 + 7 audit regression pins (`6b709da`). Re-run it as the baseline check whenever the suite changes.

The Rust memory-view crate tests offline:

```bash
cd gpui-memory-view
cargo test --offline
```

## Repository layout

```text
src/                  the Python library (zero required dependencies)
tests/                the Python test suite
bench/                the benchmark lab: runner, corpus, queries, evaluation tools
tools/mcp/            the MCP server (six tools)
tools/settings/       the plugin settings bridge and installer sync
pi/rhizoma/           the Pi / Gentle Shell extension
gpui-memory-view/     the Rust GPUI memory-view crate (rhizoma-view)
install.sh            the Pi / Gentle Shell installer
```

Legacy import paths (`smart_retrieval`, `jai_context_retrieval`, `jai_cli`) and the CLI alias `jai-ctx` stay as compatibility shims; the tool names never moved.

## Fuente única de verdad

El repositorio es la fuente única de verdad: `pi/rhizoma/` es el código fuente versionado y las copias instaladas en los hosts son artefactos generados. Para refrescar la copia instalada desde el repositorio:

```bash
python3 tools/settings/sync_installed_extension.py
```

## License

This project is licensed under [Apache 2.0-NC](LICENSE) (SPDX: `LicenseRef-Apache-2.0-NC`, see [the license repository](https://github.com/try-works/apachenc)): Apache-2.0-style permissive terms including an express patent grant, for everyone except Anthropic, PBC, its affiliates, personnel, crawlers and pipelines. It is source-available, not OSI Open Source or FSF Free Software (OSD §5 forbids person-targeted restrictions). The exclusion follows MITNC-1.0 by The Shop.