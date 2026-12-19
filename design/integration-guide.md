# Integration and extension guide — adopting and scaling Rhizoma

Tracked guide for adopting the product and extending it without touching core.
Every symbol and path below is verified in the repository at the time of writing;
the ten-key result contract and `dependencies = []` are frozen (§4).

**Rhizoma rebrand (T5):** the product was renamed from JAI Context Retrieval; every address below
is the new one. The compatibility chain keeps the old installs working: the legacy import shims
(`smart_retrieval`, `jai_context_retrieval`, `jai_cli`), the env chain `RHIZOMA_*` > `JAI_CTX_*` >
`NAN_*` > default, the settings file chain `rhizoma.json` → `jai-context-retrieval.json` →
`smart-retrieval.json` (overrides `RHIZOMA_SETTINGS` > `SMART_RETRIEVAL_SETTINGS`), the CLI alias
`jai-ctx`, the MCP legacy shim `tools/mcp/jai_context_retrieval_mcp.py`, the legacy schema
`jai-memory-view/1`, and the unchanged derived state dir `~/.engram/smart-retrieval/`.

## 1. Product surfaces

| Surface | Entry point | What it is for | One-liner | Constraints |
| --- | --- | --- | --- | --- |
| Library | `from rhizoma_core import SmartRetrieval` (`src/rhizoma_core.py`); facade `from rhizoma import ContextRetrieval` (`src/rhizoma.py`) — the legacy imports `smart_retrieval` / `jai_context_retrieval` / `jai_cli` stay as re-export shims | rank/reorder candidates you already have; the facade adds wiki/provenance side channels | `SmartRetrieval().smart_search(q, keyword_results=rows)` | never raises at call time; degrades to keyword with `degraded_reason`; `ContextRetrieval` mode `read` (default) writes nothing, `full` writes only its own wiki/provenance sidecars (`RHIZOMA_MODE`, legacy `JAI_CTX_MODE`) |
| CLI | `rhiz` (`pyproject.toml` `[project.scripts]` → `rhizoma_cli:main`, `src/rhizoma_cli.py`; legacy alias `jai-ctx`; also `python -m rhizoma_cli`) | unified product CLI: `search`, `context`, `export-view`, `backup`, `restore`, `cache` (`stats`/`verify`/`compact`/`reset`), `envelope merge` | `rhiz search --query "modelo NaN"` | exit codes 0 (JSON on stdout) / 1 (runtime or validation error) / 2 (usage); never prints a credential, starts no network of its own |
| MCP server | `tools/mcp/rhizoma_mcp.py` (stdio; `main()` serves `tools/list` + `tools/call`; the legacy path `tools/mcp/jai_context_retrieval_mcp.py` stays as a compatibility shim for direct callers) | expose the tools to Pi / Gentle Shell over MCP | registration key `rhizoma`, prefix `mcp__rhizoma__` | current shipped surface: exactly **6 tools** — `smart_search`, `find_related`, `build_context` plus the three pure read-only memory-OS curation tools `prospective_due`, `transactive_who_knows`, `schema_derive` (always published, no switch; `b50c68f`). The Pi extension keeps its own three native registrations. `tools/list` returns only enabled tools; a disabled tool fails with an error naming its switch |
| Pi extension | `pi/rhizoma/index.ts` (`register(pi)`) | host plugin: settings → env, tool registration | settings file `~/.pi/agent/rhizoma.json` (env override `RHIZOMA_SETTINGS`, legacy `SMART_RETRIEVAL_SETTINGS`; legacy file chain `jai-context-retrieval.json` → `smart-retrieval.json`) | `transport` is `"native"` or `"mcp"`, never both; `enabled: false` registers nothing; `build_context` is always loaded in both transports; the native registration stays three tools (`smart_search`, `find_related`, `build_context`) — the six-tool surface belongs to the plain MCP server |
| GPUI memory view | `gpui-memory-view/` crate (`rhizoma-view`, lib `rhizoma_view`, schema `rhizoma-view/1` with the legacy `jai-memory-view/1` still accepted) + demo binary `memory-view-demo` | read-only native-canvas memory-graph view; offline, no webview | `cargo run --bin memory-view-demo` | view never writes the corpus; bad graphs fail with a reason as data, never a panic; embed via `MemoryView::new(model, cx)` (see [gpui-memory-view/README.md](../gpui-memory-view/README.md)) |
| A2A envelope | `src/memory_envelope.py` | portable scoped memory records between agents (`envelope_version` 1) | `write_envelope(path, export_envelope(records, agent=...))` | transport ≠ auth: no network, no signing, no encryption; the receiver must apply its own scope guard (§2) |

## 2. Adoption recipes

**Local-only mode** — the privacy switch (`src/provider_config.py`: `resolve_local_only`, `enforce_local_only`):

```bash
export RHIZOMA_LOCAL_ONLY=1        # truthy: 1/true/yes/on; legacy `JAI_CTX_LOCAL_ONLY`
```

A stated non-loopback embed/rerank endpoint then raises `ValueError` naming the setting; auto-selection degrades to the keyword pool (reason `local_only_rejected`), explicit construction keeps raising. A remote default *without* a credential is not refused — nothing would send anywhere.

**Install preset with local omlx embeddings** — shipped by `pi/rhizoma/settings.example.json` (a settings artifact, not code):

```bash
./install.sh               # or copy settings.example.json to ~/.pi/agent/rhizoma.json
# embeddings: http://127.0.0.1:8082/v1, Qwen3-Embedding-8B-4bit-DWQ; rerank stays on the shared fallback
```

`install.sh` is an idempotent installer, safe to re-run over a previous install: it copies the extension files into `$PI_HOME/extensions/rhizoma` (clean over a previous copy — stale manifest-external files removed, the live `settings.json` and local `scripts/` untouched), installs the repository skills from `.agents/skills/*/` (local, git-ignored material) into `~/.agents/skills/<name>/` — the user-level Agent Skills dir Pi and Gentle Shell load — replacing each installed skill copy cleanly, migrates a pre-rename settings file but never overwrites an existing `rhizoma.json`, validates the settings and runs one offline smoke call; legacy pre-rename extension dirs are reported and left intact. `--dry-run` touches nothing; `--uninstall` removes the installed extension dir and the installed skill copies it owns, keeping `rhizoma.json`, the repository skills and unrelated skills. `python3 tools/settings/sync_installed_extension.py` (`--check` to compare only) refreshes both installed surfaces without a full reinstall.

The plugin converts settings to env via `tools/settings/settings_bridge.py` (mapping table in [tools/README.md](../tools/README.md)); invalid endpoints/types are refused at load, and no credential belongs in the file.

**Scope isolation guard** (opt-in; `src/memory_scope_guard.py`):

```python
from candidate_store import resolve_candidate_source
from memory_scope_guard import GuardedCandidateSource

guarded = GuardedCandidateSource(resolve_candidate_source(),
                                {"project": "agent-a"},          # caller_scope, validated at construction
                                allow_unscoped=False)            # deny-unscoped default
```

Enforces the scope filter at the storage boundary; out-of-scope writes raise `ScopeViolationError` (all-or-nothing batches); it is a boundary guard, not an identity system.

**Durable ledger + episodic persistence** (opt-in `path=`; inert without it):

```python
from memory_manager import MemoryManager
from memory_stack import EpisodicMemoryAdapter

manager = MemoryManager(path="~/memory/ledger.json")        # versioned deterministic JSON, atomic replace
episodic = EpisodicMemoryAdapter(path="~/memory/episodes.json")  # append-only versioned log (EPISODIC_VERSION)
```

Loud on corrupt / unknown-version / wrong-shape files; never a silent empty start.

**Exact keyword index ranking (opt-in; `de8b26a`)** — the keyword branch can rank
through `src/keyword_index.py` instead of the shipped default loop:

```python
retriever = SmartRetrieval(keyword_index=True)     # or ContextRetrieval(keyword_index=True)
```

The flag forwards only to the default-constructed retriever; **default off
leaves the shipped path byte-for-byte unchanged** — no settings-bridge keys, no
env vars, no persistence. When on, the branch builds/reuses a single-slot index
over the eligible (post-scope) rows, recomputed each search (no stale cache);
the index supplies the k_top-th overlap threshold via partial selection, while
every output value still comes from the rows themselves. It declines to the
untouched default loop for `k_top <= 0`, invalidation factor outside
`{0.0, 1.0}`, unimportable module, refused rows, non-numeric score (same error)
and fewer hits than `k_top`. Parity: byte-identical output proven by 15
differential tests (`tests/test_keyword_index_integration.py`). Measured
(`bench/keyword_index_bench.py --sizes 2000,8000,16000`, seed 42): ranking
speedup 2.0–2.6x (p50/p95); end-to-end ~1.1x, diluted by the shared
full-corpus candidate build the index does not replace; one-time pool index
build 27–224 ms reported as `warmup_ms`; the bench loop disables cyclic GC
(documented). Local record §29.

**Backup / restore and cache maintenance** (`src/memory_backup.py`, `src/cache_maintenance.py`):

```bash
rhiz backup --out bundle.zip ~/.engram/smart-retrieval/embeddings.json   # deterministic, sha256 manifest
rhiz restore bundle.zip --target ./restore          # two-phase: validate, then write; overwrite refused by name
rhiz cache stats  ~/.engram/smart-retrieval/embeddings.json   # read-only JSON shape
rhiz cache verify ~/.engram/smart-retrieval/embeddings.json   # replay snapshot + journal
rhiz cache compact ~/.engram/smart-retrieval/embeddings.json  # fold journal, atomically
rhiz cache reset  ~/.engram/smart-retrieval/embeddings.json --backup ./cache-backup   # verified move before purge
```

`migrate_sidecar` refuses unknown sidecar versions loudly (`UnsupportedSidecarVersionError`).

**A2A envelope export / merge** (`src/memory_envelope.py`):

```python
from memory_envelope import export_envelope, write_envelope, parse_envelope, merge_envelopes

env = export_envelope(records, relations, agent="agent-a", scope={"project": "p1"})
write_envelope("outbox.json", env)
report = merge_envelopes(parse_envelope(local), parse_envelope(incoming))  # append-only, MergeReport
```

Or `rhiz envelope merge local.json incoming.json --out merged.json`. **Warning:** the envelope carries scope but the library does not enforce it on import — the receiver must apply its own `GuardedCandidateSource` (or `enforce_scope`) before ingesting; transport is not auth.

**Export to the GPUI view + embedding the crate**:

```bash
rhiz export-view --out graph.json --demo            # or --from-file nodes.json --relations-file rels.json
```

`src/memory_view_export.py` (`export_graph`, `graph_to_json`, `write_graph`, `SCHEMA_ID = "rhizoma-view/1"`; the reader still accepts the legacy `jai-memory-view/1`) writes the canonical, atomically-written graph JSON. The Rust host embeds it (`gpui-memory-view/README.md`):

```rust
let view = cx.new(|cx| MemoryView::new(model, cx)
    .with_layout_mode(LayoutMode::LayerColumns)
    .with_palette(Palette::observatory()));
```

## 3. Extension points (add without modifying core)

**Provider** — `register_provider(name, factory)` in `src/provider_config.py` adds a name to `PROVIDER_REGISTRY` (duplicate names raise unless `replace=True`; `auto` is refused). Config chains are ordered tuples — `EMBED_BASE_URL_CHAIN`, `EMBED_API_KEY_CHAIN`, `EMBED_MODEL_CHAIN` (+ `RERANK_*`) — most specific first: `RHIZOMA_EMBED_*` beats `JAI_CTX_EMBED_*` beats `NAN_EMBED_*` beats the shared `NAN_BASE_URL`/`NAN_API_KEY`. Resolution order overall: explicit argument → `RHIZOMA_*` → legacy `JAI_CTX_*` → legacy `NAN_*` → default.

**Candidate source** — `src/candidate_store.py`. `CandidateStore` is a structural Protocol (`name`, `last_error`, `is_available`, `search`, `add`, `upsert`, `delete`); register with `register_candidate_source(name, factory, *, replace=False)` (shipped names — `engram`, `memory`, `caller` — are not taken over without `replace=True`), select with `NAN_CANDIDATE_SOURCE` via `resolve_candidate_name` (unknown value raises; a typo never looks like a working configuration). Read-only adapters (`EngramCandidateStore`) refuse writes with `ReadOnlyCandidateStoreError`; writable ones (`InMemoryCandidateStore`, `CallerCandidateStore`) are all-or-nothing on batches. Scope filtering reuses `normalize_scope` / `scope_matches` (`kind`, `project`, `user`, `agent`, `visibility` exact; `min_trust`; inclusive `since`/`until`).

**Memory port adapter** — `src/memory_stack.py`. `MemoryPort` is structural (`name`, `read`, `write`); register with `register_adapter(name, adapter)`, select with `RHIZOMA_MEMORY_LAYERS` (legacy `JAI_CTX_MEMORY_LAYERS`; blank/`off`/`-` = empty stack; unknown raises). `LAYER_ORDER` (`l1`, `l2`, `ram`, `gpu`, `disk`) and `FUNCTIONAL_LEVELS` (L0–L5: `working`, `short_term`, `long_term`, `knowledge`, `episodic`, `relational`) are disjoint vocabularies; `MemoryManager` composes the functional levels.

**Graph port** — `src/graph_ports.py`. `register_graph_adapter(name, adapter)` / `resolve_graph_adapter` / `configured_graph_adapter` (`RHIZOMA_GRAPH_ADAPTER`, legacy `JAI_CTX_GRAPH_ADAPTER`; blank/`off`/`-` → `None`, unknown raises). Shipped adapters: `InMemoryGraphAdapter` and `SqliteCTEAdapter` (stdlib recursive CTE, cycle-safe, budgeted; read-only never creates or writes); `adapt_relations` bridges a `MemoryGraph`. `ExpandPortAdapter(port, depth=1)` is the opt-in bridge to `SmartRetrieval(relationships=...)`, never wired by default. Local Neo4j: `src/neo4j_port.py`, registered explicitly with `register_neo4j_adapter()`, driver imported lazily ([design/neo4j-local-support.md](neo4j-local-support.md)).

**Vector index seam** — the seam is `register_candidate_source`, and the lazy-import rule is testable: `OPTIONAL_VECTOR_MODULES` (`faiss`, `faiss_cpu`, `hnswlib`, `pgvector`, `psycopg`, `psycopg2`, `qdrant_client`, `chromadb`) is never imported at load — an adapter for one is a factory registered at runtime, and its import lives there (`tests/test_candidate_store.py` pins both). Qdrant-class vector backends stay **deferred** — they are not required and must not be added on preference. The measured reopen condition (`design/audit-integration.md` §5.10.1, `design/memory-architecture.md`): the p95/corpus clauses are **triggered** — `bench/scaling_bench.py` (seed 42, 20 queries, top_k 10) measured p95 crossing 200 ms between 16 000 and 32 000 docs (p50/p95 126.80/182.42 → 261.54/370.79 ms) and 500 ms between 32 000 and 64 000 (261.54/370.79 → 507.55/636.46 ms); the ≳50 000 clause is met at 64 000 (p95 636.46 ms) — linear (128× corpus → 140× p50, 147× p95). The first answer shipped is the stdlib **exact keyword index** (`src/keyword_index.py`, opt-in, derived RNA), measured exact at 500–64 000 docs; after the top-k partial-selection optimization (`5009b81`) the p50 speedup is 60.5x–81.6x across 500–32 000 docs and 65.8x at 64 000, and the recorded 16 000-doc p95 dense-posting anomaly is **eliminated** (index p95 2.025 ms vs exhaustive 115.60 ms at 16 000; the residual 64 000 p95 is an intermittent GC/allocation pause in the bench process, not algorithmic; `bench/keyword_index_bench.py`; local record §27.4 and §28.1). It is wired behind the explicit opt-in flag (`de8b26a`, local record §29) — flag name, default-off parity and the measured ranking/end-to-end figures are in §2 above. A semantic ANN bottleneck remains a separate, untested clause. The criterion is a measured trigger, never a preference.

**New MCP tool** — add the descriptor to the `TOOLS` dict in `tools/mcp/rhizoma_mcp.py` (name, description, `inputSchema`), a `run_*` handler on the shared execution path, and a structured error for the disabled case naming the switch; `tools/list` and `handle_call` pick it up through `enabled_tool_names()`. Test it in `tools/mcp/test_mcp.py`, which sets `NAN_TELEMETRY_MODE=test` itself so harness calls never pollute the real log.

**New bench instrument** — `bench/` is the lab: add a deterministic, offline, seeded slice (pattern: `bench/memory_eval.py` ability keys, `bench/scaling_bench.py`, `bench/reflection_eval.py`), record figures in `bench/README.md` and the local `docs/benchmark.md` record, and keep the rule: own scenario only, no external dataset, no comparative percentage claims (S18, §4).

## 4. Compatibility guarantees and rules

- **`dependencies = []`** (`pyproject.toml`); the keyword fallback needs no key and no network. Optional extras name capabilities and install nothing required (`nan` = openai SDK; `late-interaction` is empty on purpose).
- **Keyword fallback without a key** is the floor: no key → keyword path, not an error; degradation is stated (`degraded_reason`), never silent.
- **Result contract frozen**: the ten keys of `smart_search` results (`id`, `title`, `content`, `keyword_score`, `semantic_score`, `rerank_score`, `fusion_score`, `hybrid_score`, `provider`, `tier`) — no added or renamed keys. Optional fields are additive and opt-in (`score_parts` under `NAN_EXPLAIN=1`; telemetry schema version 2 extras).
- **Inert by default**: every opt-in module (scope guard, envelope, backup, stack layers, graph ports, router, dedup, invalidation) resolves nothing, writes nothing and imports nothing optional until you switch it on. Pinned by tests (e.g. `test_stack_from_env_is_inert_by_default_and_touches_no_adapter`, `test_importing_the_module_loads_no_optional_vector_dependency`).
- **Stdlib-first**: sqlite3, zipfile, hashlib, json only; third-party code is always a lazily-imported registered factory.
- **Append-only / versioned sidecars, backup before destructive maintenance**: caches are content-addressed RNA; the embedding cache is snapshot + JSONL journal + compaction; `cache reset` moves files to a verified backup location before purging; backup bundles are deterministic with a sha256 manifest; `migrate_sidecar` refuses unknown versions loudly.
- **DNA/RNA distinction** (`design/memory-architecture.md`, *DNA/RNA layered memory model*; `design/audit-integration.md` §5.9): DNA = durable source-of-truth records (manager ledger, episodic log, sidecars, graph, envelope, backups, retention, schema); RNA = content-addressed regenerable expression (embedding/rerank caches, working/short-term, activation, metamemory, transactive index) — persistence is for speed, not truth. Translation (ranking/fusion, context builder, scope guard) is per-query output, never persisted as truth.
- **No network, no scheduler in the library**: consolidation and reflection are explicit callable steps; scheduling, auth identity and transport stay host-owned.
- **S18**: no comparative percentage claims across benchmarks; third-party figures stay `documented` and are never compared.
- **Conventional Commits** (`docs(platform): …` style), one commit per reviewable unit; human-facing records in `docs/**` are local untracked material (`.gitignore`), tracked design records live under `design/`.

## 5. Extension checklist

Before shipping a change to any surface above:

1. **Packaging**: new `src/` module → add it to `pyproject.toml` `[tool.setuptools] py-modules`; `tests/test_packaging.py` pins registration, no stale entries, and `dependencies = []`.
2. **Inertness pin**: any new opt-in module gets a test proving default inertness (nothing resolved/written/imported at load).
3. **RED-first contract tests**: behavior changes land test-first (RED observed failure → GREEN); the result contract and CLI exit codes are asserted through the public interface, never internal storage.
4. **Bench slice** when behavior changes measurably: add/extend a `bench/` instrument, record figures, keep S18.
5. **Sync check**: `python3 tools/settings/sync_installed_extension.py --check` (expect 9 OK — the three extension files in each of the two host dirs plus the three installed skill files; `tests/test_installed_extension_sync.py` pins the contract) after any extension-source or skill change.
6. **Full suite**: `.venv/bin/python -m pytest` — current record **2658 passed, 197 subtests**, zero failures; offline integration `python3 tools/e2e/e2e_agentic.py --offline` → PASS (13/13).

## Appendix — verification commands

```bash
.venv/bin/python -m pytest                                  # full suite (testpaths: tests, tools, bench)
python3 tools/settings/sync_installed_extension.py --check  # installed-extension + skills sync, expect 9 OK
python3 tools/e2e/e2e_agentic.py --offline                  # offline integration scenario, 13/13 checks
python3 bench/run_benchmark.py                              # regenerate the published measurement record
python3 bench/scaling_bench.py                              # linear-scan scaling curve (reopen-condition evidence)
python3 bench/audit_queries.py                              # proves paraphrases share no content word
```

The CLI itself is verifiable with `rhiz --help` and each subcommand's `--help` (legacy alias
`jai-ctx`); every command documents its exit codes in its epilog (`src/rhizoma_cli.py`).
