# Rhizoma

*the root network that remembers* — el pensamiento en red: a root network without a centre, spreading through the ground; the image of memory distributed between agents.

Semantic retrieval for memories and wikis — embeddings + rerank layered over the candidate lists you already have, with a zero-dependency keyword fallback. It works with Engram today and the provider is a setting, not a requirement. The distribution is `rhizoma`; the modules are `rhizoma_core`, the `rhizoma` facade and `rhizoma_cli` (the legacy import paths `smart_retrieval`, `jai_context_retrieval` and `jai_cli` stay as re-export shims), the published retrieval tools are `smart_search`, `find_related` and `build_context`, and the MCP server `tools/mcp/rhizoma_mcp.py` additionally exposes three pure read-only memory-OS curation tools — `prospective_due`, `transactive_who_knows` and `schema_derive`.

[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![Zero required deps](https://img.shields.io/badge/deps-zero-green.svg)](pyproject.toml)
[![Optional NaN provider](https://img.shields.io/badge/provider-nan-orange.svg)](https://nan.builders)
[![Tests](https://img.shields.io/badge/tests-passing-brightgreen.svg)](tests/)

## Why

Keyword search misses semantic connections: "proveedor inference" will not find "configurar modelo NaN", and when no word is shared there is no result at all. This module layers on top of keyword results, scores them semantically and re-ranks them — it never replaces Engram, it enhances it where keyword falls short.

| You ask | Engram / keyword finds | With this module |
| :--- | :--- | :--- |
| "how do I wire up the credentials for the semantic service" | nothing — no word in common | the memory about setting `NAN_API_KEY` |
| "keep several lines of work alive without disturbing the checkout" | nothing | the memory about `git worktree` |
| "git worktree management" | already correct | still correct, with better neighbours |

Measured on 79 queries without the lexical class regressing — see [Benchmarks](#benchmarks).

## How it fits together

Engram owns the memories; this module owns the ranking. Each piece is a separate file with its own tests, and the plugin only decides how the capability is reached.

```mermaid
flowchart LR
    Q([agent query]) --> SS{smart_search}
    SS -->|candidates passed in| CAND[mem_search results]
    SS -->|nothing passed in| DB[(Engram store<br/>~/.engram/engram.db<br/>read-only)]
    DB --> CAND
    CAND --> STORE[EmbeddingStore<br/>content-hash cache<br/>corpus embedded once]
    STORE --> COS[cosine query vs docs]
    STORE --> RRK[rerank top-N<br/>default 20]
    COS --> FUSE[Fusion<br/>weighted · rrf · gated]
    RRK --> FUSE
    FUSE --> TIER[Tiering<br/>per-query z-score + margin]
    TIER --> OUT([ranked results<br/>smart · soft · weak])

    subgraph fallback [never fails]
        KW[KeywordProvider<br/>pure stdlib, 0.1 ms]
    end
    SS -.->|no key, no network,<br/>or any provider error| KW
    KW --> OUT
```

Deliberate non-goals: no vector database, no ANN index, no daemon, no required dependency. At tens of thousands of memories a linear cosine scan is exact and fast enough, and infrastructure would trade the 0.1 ms fallback for a service to operate.

## Features

| Method | Signature | Yields |
|---|---|---|
| `smart_search` | `smart_search(query, keyword_results=None, top_k=10)` | your candidates reordered, each with `id`, `title`, `content`, `keyword_score`, `semantic_score`, `rerank_score`, `fusion_score`, `hybrid_score`, `provider`, `tier`, plus `degraded_reason` when the semantic provider was lost |
| `find_related` | `find_related(obs_id, content=None, corpus=None, top_k=5)` | `[{"id", "title", "similarity"}, ...]` sorted by semantic closeness |
| `build_context` | `build_context(query, max_tokens, scope=None, top_k=None)` | one packed context: `text`, `items`, `dropped`, `tokens_used`, `max_tokens` — the same retrieval as `smart_search`, packed into a strict `max_tokens` budget, ordered by relevance, trust and recency, deduplicated by id and content |
| `prospective_due` | `prospective_due(intentions, now, event=None)` | read-only query over prospective intentions: `due` ids (time-triggered, due at the injected `now`, inclusive boundary), `triggered` ids (event-triggered matching `event`, when given), `pending` and `upcoming` ids, in the module's documented total order |
| `transactive_who_knows` | `transactive_who_knows(records, query, scope_kind=None, limit=None)` | ranked owner matches `{"owner", "score"}` + `count` from the read-only who-knows-what index over caller-curated records (topic/tag exact match, keyword overlap), optional scope narrow and limit |
| `schema_derive` | `schema_derive(episodes, min_support=None, max_gist_tokens=None)` | derived gist schema records (`id`, `topic`, `gist`, `source_ids`, `tags`, `token_count`, `gist_coverage`) + `count` from deterministic episode→schema extraction |

**When to use:**

- `smart_search`: use *after* `mem_search` on a broad or ambiguous topic, or when `mem_search` returned too many plausible hits. For the first stage, pass **3-8 distinctive terms** (not a sentence).
- `find_related`: with a semantic provider, give it an `obs_id` and it resolves the observation and its candidate pool from Engram itself — useful exactly when you do *not* have candidates in hand. Pass `content` or `corpus` to supply your own instead; fetching then covers only what is missing.
- `build_context`: when a prompt needs one packed context instead of a ranked list (`src/context_builder.py`, stdlib token heuristic by default, injectable counter); it is read-only in both context modes and always loaded — the two tool switches cannot hide it.
- `prospective_due`: when an agent needs to know which intentions are due now, or which event intentions a trigger matches. The clock is injected (`now`, a timezone-aware ISO-8601 instant), never read from the system, so the answer is deterministic and replayable.
- `transactive_who_knows`: when an agent needs "who knows about X" over records it already curated. A read-only question over the existing scopes; it never authorises across scope boundaries — authorisation stays the caller's own scope filter.
- `schema_derive`: when a group of tagged episodes should collapse into one citable gist, with coverage and compression measurable. Deterministic curation over explicit structured fields — no model, no network, no writes.

**Agent-contextual scope filtering** (opt-in per call): `smart_search`, `find_related`, `ContextRetrieval.search`/`context` and the MCP tools accept a `scope` mapping — `kind`, `project`, `user`, `agent` and `visibility` match exactly, `min_trust` requires the item's trust to be at least the value, `since`/`until` are inclusive on `created_at` (`candidate_store.scope_matches`). A scope is a filter, not a rewrite: it removes candidates that do not belong to this agent, project or user, so a programming agent does not pull a research agent's context. Absent or empty scope changes nothing — the default behaviour is untouched.

`tier` is `smart`, `soft`, `weak` or `keyword`. The first three are **relative to the query** — a z-score plus top-1 margin computed over that result set (`src/tiering.py`), not fixed cuts: `smart` means "clear outlier here", not "good in absolute terms", and a two-row result set collapses to `weak`. `keyword` means the fallback ran. Scores are equally local: `hybrid_score` is not comparable across queries, and on the keyword path it is a raw term-match count (0..8), not a similarity.

Everything else is opt-in and selectable (files in [Design](#design), measured effects in [Optional capabilities](#optional-capabilities)): swappable provider (NaN / OpenAI-compatible / keyword), fusion, rerank depth, cache location and candidate source; per-tool loading (`enableSmartSearch` / `enableFindRelated`); the `ContextRetrieval` facade with `RHIZOMA_MODE=read` (default, writes nothing) or `full`; a Pi plugin (with `enabled` and `transport` flags), a plain MCP server (six tools: the three retrieval/context tools plus three pure read-only memory-OS curation tools), the `rhiz` product CLI (`src/rhizoma_cli.py`, legacy alias `jai-ctx`, console script over the shipped modules), or the library imported directly — zero required dependencies on every route; and `bench/` to measure your own corpus. The library's code default endpoint is the legacy NaN one because its embeddings and rerank are unmetered, but a fresh plugin install ships the embedding preset pointed at the local omlx server (see [Install](#install)), any OpenAI-compatible endpoint works, and either capability can point anywhere.

### Repository and naming

The Rhizoma rebrand renamed every address; the tools did not move. The renamed surfaces: distribution `rhizoma`, modules `rhizoma_core` / `rhizoma` (facade) / `rhizoma_cli` — with the legacy re-export shims `smart_retrieval`, `jai_context_retrieval` and `jai_cli` still importable beside them — CLI `rhiz` (legacy alias `jai-ctx`), MCP server `tools/mcp/rhizoma_mcp.py` (the legacy path `tools/mcp/jai_context_retrieval_mcp.py` stays as a compatibility shim for direct callers), MCP registration key `rhizoma` with its prefix `mcp__rhizoma__`, Pi extension `pi/rhizoma/`, skill `.agents/skills/rhizoma-master/`, settings file `~/.pi/agent/rhizoma.json` with the env override `RHIZOMA_SETTINGS` (legacy `SMART_RETRIEVAL_SETTINGS`) and the legacy file chain `~/.pi/agent/jai-context-retrieval.json` → `~/.pi/agent/smart-retrieval.json` when the new one does not exist yet, settings key `rhizomaMode` (legacy `jaiContextMode` still read), env family `RHIZOMA_*` with the legacy chain `JAI_CTX_*` → `NAN_*` → default, GPUI crate `rhizoma-view` (lib `rhizoma_view`, schema `rhizoma-view/1` with the reader still accepting the legacy `jai-memory-view/1`), demo binary `memory-view-demo`, and the repository directory `jai_org_tools/jai_rizhoma/` (renamed from `rhizoma`). What does **not** move: the six tool names `smart_search`, `find_related`, `build_context`, `prospective_due`, `transactive_who_knows` and `schema_derive`, the tool-side settings keys `enableSmartSearch` / `enableFindRelated`, the ten-key result contract, and the derived state directory `~/.engram/smart-retrieval/`, which stays on purpose (out of scope).

**Una sola fuente de verdad.** Todo vive en este repositorio: el código, las pruebas, el diseño y los documentos locales. Las copias instaladas de la extensión (`~/.gentle-shell/agent/extensions/rhizoma` y `~/.pi/agent/extensions/rhizoma`) y las copias instaladas de los skills (`~/.agents/skills/<name>/`) son artefactos generados: sincronízalas con `python3 tools/settings/sync_installed_extension.py` y nunca las edites a mano. La familia de configuración es `RHIZOMA_*` (cadena legacy `JAI_CTX_*` > `NAN_*` > defecto) y el modo por defecto es `read`: sin configuración explícita no se escribe nada; `full` es opt-in. La guía corta en español — las tres capacidades, los dos modos y el contrato congelado de `smart_search` y `find_related` — vive en `docs/rhizoma.md` (material local no versionado).

## Install

```bash
cd jai_rizhoma                 # this repository
pip install -e .              # core module — the keyword fallback needs nothing else
pip install -e ".[nan]"       # optional: the openai SDK, only if you want OpenAIProvider
pip install -e ".[dev]"       # optional: pytest, to run the suite
pip install -e ".[late-interaction]"   # declares MaxSim; the extra is empty on purpose (no torch/faiss/colbert-ai)
```

No mandatory dependencies (`dependencies = []`); the fallback path is pure standard library.

### Plugin and skills install

`./install.sh` is the installer for the Pi / Gentle Shell hosts — idempotent, safe to re-run over a previous install:

```bash
./install.sh               # install / clean reinstall
./install.sh --dry-run     # show what would change, touch nothing
./install.sh --uninstall   # remove the installed extension copy and the installed skill copies
```

A (re)install does five things:

1. **Installs the agent skills.** The repository skills in `.agents/skills/*/` — local, git-ignored material, never committed — are copied into `~/.agents/skills/<name>/`, the user-level Agent Skills directory Pi and Gentle Shell load. Each installed copy is replaced cleanly: the previous installed copy of that skill is removed first, so files it kept that the repository version no longer has cannot survive.
2. **Installs the extension.** `index.ts`, `settings.example.json`, `README.md` and the `scripts/nan_api_key.sh` helper are copied into `$PI_HOME/extensions/rhizoma` (`$PI_HOME` defaults to `~/.pi/agent`), cleaning over a previous copy: stale files outside the current manifest are removed, while the live `settings.json` and the local material under `scripts/` are never touched.
3. **Reports legacy directories.** Pre-rename extension dirs (`extensions/jai-context-retrieval`, `extensions/smart-retrieval`) are reported and left intact — user material from before the rename, never deleted by the installer.
4. **Writes settings, never overwrites.** `$PI_HOME/rhizoma.json` is written only when absent; a pre-rename settings file (`jai-context-retrieval.json` → `smart-retrieval.json`) is migrated first with its own config preserved.
5. **Validates and smokes.** The settings file is validated through `tools/settings/settings_bridge.py` against the real schema, then one offline `smart_search` call runs as the end-to-end smoke.

`--uninstall` removes the installed extension dir and only the installed skill copies whose names match the repository's skills: it keeps `rhizoma.json` (your settings file), the repository skills (source material) and any unrelated skill under `~/.agents/skills/`; legacy pre-rename dirs are reported and left intact. Nothing needs root, nothing outside your home agent dirs (`$PI_HOME` and `~/.agents/skills`) is touched, and no credential is read or printed.

To refresh the installed copies without a full reinstall, `python3 tools/settings/sync_installed_extension.py` covers both surfaces — the extension files in the two host dirs (`~/.gentle-shell/agent/extensions/rhizoma`, `~/.pi/agent/extensions/rhizoma`) and the skills in `~/.agents/skills/`; `--check` compares without writing.

The plugin install (or copying `pi/rhizoma/settings.example.json` to `~/.pi/agent/rhizoma.json` — the legacy `jai-context-retrieval.json` / `smart-retrieval.json` are still read when the new one is absent) ships the embedding preset pointed at the local omlx embeddings server — `http://127.0.0.1:8082/v1`, model `Qwen3-Embedding-8B-4bit-DWQ` — with rerank left on the shared fallback. That preset lives in the settings file, not in the code: with no settings file and no env, the code default endpoint is still the legacy one documented in [Settings](#settings).

**Tilde paths.** Cache paths (`NAN_CACHE_PATH`, `NAN_RERANK_CACHE_PATH`) and the memory-graph path (`NAN_MEMORY_GRAPH_PATH`) with a leading `~` are expanded at resolution (`cfead41`, `183f982`): a `~/…` value writes under `$HOME` instead of creating a `./~/` tree under the cwd. Everything else keeps its documented meaning — blank/unset, `-`/`off`, precedence and relative paths are unchanged.

## Quick start

```python
from rhizoma_core import SmartRetrieval    # the legacy import `smart_retrieval` stays as a shim

retriever = SmartRetrieval()          # semantic if an embed credential is set (RHIZOMA_*, legacy JAI_CTX_* or NAN_*), else keyword — no network on construction

# 1. Rank candidates you already have (from Engram or anywhere else).
results = retriever.smart_search(
    "como configurar modelo NaN",
    keyword_results=mem_search("como configurar modelo NaN"),   # your Engram call
    top_k=10,
)
for r in results:
    print(r["tier"], round(r["hybrid_score"], 3), r["title"])

# 2. Discover memories related to one you are reading.
obs = mem_get_observation(42)
related = retriever.find_related(42, content=obs["content"], corpus=my_corpus, top_k=5)
```

These are library calls: they rank what you hand them and fetch nothing themselves — the Engram reads happen on the tool path (`run_smart_search` / `run_find_related`), which resolves what the caller leaves out. `smart_search` reorders candidates: pass them from `mem_search`, or omit `keyword_results` — it then reads Engram's candidate pool read-only, unless that is disabled in settings. `find_related` is the reverse: with only an `obs_id` it resolves the observation and builds its pool from Engram itself, while explicit `content` or `corpus` are used as-is and only what is missing is fetched.

At call time nothing raises: the per-situation outcomes are the table in [Graceful degradation](#graceful-degradation). Configuration errors fail fast on purpose (`NAN_STRATEGY=bogus`, or the older `NAN_FUSION=bogus`, raises `ValueError`).

To skip Engram plumbing entirely, `EngramSource` reads `~/.engram/engram.db` read-only:

```python
from sources import EngramSource
candidates = EngramSource().candidates("modelo NaN", top_k=40)   # [] if the DB is absent or unreadable
```

## Settings

Provider-neutral names are `RHIZOMA_*`; the legacy `JAI_CTX_*` and `NAN_*` names keep working field by field, and an explicit `RHIZOMA_*` wins. Resolution order is **explicit constructor argument → `RHIZOMA_*` → legacy `JAI_CTX_*` → legacy `NAN_*` → default**; an empty or blank variable means "not set" and falls through. A non-numeric policy value or an unknown provider name raises `ValueError` naming what to fix. `ProviderConfig` masks both credentials in every rendering (`repr`, `str`, `redacted()`), and neither `fingerprint()` nor `rerank_fingerprint()` contains a credential — moving a key never invalidates a cache, moving an endpoint always does. `PROVIDER_REGISTRY` / `register_provider(name, factory)` is where provider names live (`nan`, `keyword`, `openai`).

The `Default` column below is the **code default**, used when nothing is set — the legacy fallback path. A fresh plugin install is not on it for embeddings: the shipped `settings.example.json` preset points embeddings at the local omlx server (`http://127.0.0.1:8082/v1`, `Qwen3-Embedding-8B-4bit-DWQ`), and the plugin converts those settings to the same `NAN_EMBED_*` / `RHIZOMA_EMBED_*` variables the table documents.

| Setting | Generic | Legacy chain | Default |
|---|---|---|---|
| embed endpoint | `RHIZOMA_EMBED_BASE_URL` | `JAI_CTX_EMBED_BASE_URL` → `NAN_EMBED_BASE_URL` → `NAN_BASE_URL` | `https://api.nan.builders/v1` |
| embed credential | `RHIZOMA_EMBED_API_KEY` | `JAI_CTX_EMBED_API_KEY` → `NAN_EMBED_API_KEY` → `NAN_API_KEY` | unset → keyword fallback |
| embed model | `RHIZOMA_EMBED_MODEL` | `JAI_CTX_EMBED_MODEL` → `NAN_EMBED_MODEL` | `qwen3-embedding` (4096 dims, unmetered) |
| rerank endpoint | `RHIZOMA_RERANK_BASE_URL` | `JAI_CTX_RERANK_BASE_URL` → `NAN_RERANK_BASE_URL` → `NAN_BASE_URL` | `https://api.nan.builders/v1` |
| rerank credential | `RHIZOMA_RERANK_API_KEY` | `JAI_CTX_RERANK_API_KEY` → `NAN_RERANK_API_KEY` → `NAN_API_KEY` | unset |
| rerank model | `RHIZOMA_RERANK_MODEL` | `JAI_CTX_RERANK_MODEL` → `NAN_RERANK_MODEL` | `rerank` (Qwen3-Reranker-8B, unmetered) |
| timeout (s) | `RHIZOMA_TIMEOUT` | `JAI_CTX_TIMEOUT` → `NAN_TIMEOUT` | `30` |
| retries | `RHIZOMA_MAX_RETRIES` | `JAI_CTX_MAX_RETRIES` → `NAN_MAX_RETRIES` | `2` |
| retry wait cap (s) | `RHIZOMA_MAX_RETRY_WAIT` | `JAI_CTX_MAX_RETRY_WAIT` → `NAN_MAX_RETRY_WAIT` | `5` |
| provider | `RHIZOMA_PROVIDER` | `JAI_CTX_PROVIDER` → `NAN_PROVIDER` | `auto` (`auto` / `nan` / `keyword` / `openai`) |
| strict | `RHIZOMA_STRICT` | `JAI_CTX_STRICT` → `NAN_STRICT` | off (only the literal `1` enables it) |
| local-only guard | `RHIZOMA_LOCAL_ONLY` | `JAI_CTX_LOCAL_ONLY` | off; truthy values (`1`/`true`/`yes`/`on`) require loopback embed/rerank endpoints |

The local-only guard is the privacy switch for a fully local suite: with it on, a stated non-loopback embed or rerank endpoint raises `ValueError` naming the setting, and the guard is enforced at every construction boundary — resolution, directly built `ProviderConfig` objects and every client build path, `OPENAI_BASE_URL` included — so no injected configuration can reach a remote endpoint while the guard is on. A capability left on the shipped remote default *without* a credential is not refused: nothing would send anywhere, and the keyword fallback stays available. Auto-selection degrades to the keyword pool under a rejected configuration instead of failing retrieval (the recorded reason is `local_only_rejected`); explicit construction keeps raising the named error, and strict mode raises like any other lost semantic arm. The MCP openai probe answers `False` for a rejected configuration, offline — a URL classification, never a network probe. Plugin setting `localOnly` (boolean).

NaN's embeddings and rerank consume **zero credits** (unmetered). The remaining variables keep their `NAN_*` spelling:

| Env variable | Default | Meaning |
|---|---|---|
| `NAN_BASE_URL` | `https://api.nan.builders/v1` | shared OpenAI-compatible base URL for whichever capability has no URL of its own |
| `NAN_EMBED_INSTRUCTION` | unset → off | query-side task instruction, prefixed as `Instruct: <instruction>` then `Query: <text>`; documents never carry it, and the cache keys on the text sent, so setting it is a miss. Plugin setting `embedInstruction` |
| `NAN_EMBED_MAX_CHARS` | unset → off | character cap per text sent to the embedder, queries included (never rerank texts or the batch total); unset, blank, `0` or negative means off. Plugin setting `embedMaxChars` |
| `NAN_EMBED_BASE_URL_B` / `NAN_EMBED_MODEL_B` / `NAN_EMBED_API_KEY_B` | unset / unset / embed key | **benchmark only**: second endpoint, model and credential for the A/B (`--embed-base-url-b`, `--embed-model-b`); the provider never reads them |
| `NAN_CACHE_PATH` | `~/.engram/smart-retrieval/embeddings.json` | embedding vector cache; `-` or `off` keeps it in memory only. The shipped plugin preset sets `cachePath` to this path explicitly, so a fresh install persists from the first call; `null` there emits nothing and the MCP/tool path resolves this same default, while the bare library stays in memory unless given a path. Plugin setting `cachePath` |
| `NAN_RERANK_CACHE_PATH` | beside the embedding cache (`rerank.json`) | per-document rerank score cache keyed on rerank endpoint, model, query text and each document's content; `-` / `off` disables. Plugin setting `rerankCachePath` |
| `NAN_CACHE_COMPACT_ENTRIES` | unset → 4× snapshot (floor 256) | journal lines allowed to shadow the embedding snapshot before compaction; a positive integer pins the count |
| `NAN_POOL_WIDTH` | `max(4 * top_k, 60)` | how many candidates the lexical first stage fetches when `smart_search` reads Engram's pool (still returns `top_k`); a caller-supplied pool is never over-fetched. Non-positive integers fall back to the default |
| `NAN_ENGRAM_DB` | `~/.engram/engram.db` | the Engram store read, always read-only. Plugin setting `engramDb` |
| `NAN_USE_ENGRAM_CANDIDATES` | `true` | `false` disables the automatic candidate-pool read from Engram. Plugin setting `useEngramCandidates` |
| `NAN_TOP_K` | `10` | default `top_k` on the MCP tool path. Plugin setting `topK` |
| `NAN_RERANK_DEPTH` | `20` | how many head candidates the reranker sees. Plugin setting `rerankDepth` |
| `NAN_STRATEGY` | `weighted` | `weighted` / `rrf` / `gated` / `keyword`; unknown raises. `NAN_FUSION` is the pre-T6 spelling and `NAN_STRATEGY` wins when both are set. Plugin setting `fusion` |
| `NAN_ROUTER` | `off` | `on` routes each query through `R0`..`R8` (`src/query_features.py`, stdlib only); an explicit `NAN_STRATEGY`/`NAN_FUSION` wins, unknown values raise |
| `NAN_DEDUP_THRESHOLD` | `0.8` | Jaccard cut of the opt-in `SemanticDedup` in `(0, 1]`; read only when a dedup stage is injected; out-of-range or non-numeric raises |
| `NAN_INVALIDATIONS_PATH` | beside the embedding cache (`invalidations.json`) | invalidation sidecar for the opt-in `InvalidationStage`; `-` / `off` disables; missing or corrupt is an empty sidecar |
| `NAN_MEMORY_GRAPH_PATH` | beside the embedding cache (`memory_graph.sqlite3`) | relationship sidecar for the opt-in memory-relations hop; opened read-only and never created; `-` / `off` disables |
| `NAN_CANDIDATE_SOURCE` | `engram` | candidate store: `engram`, `memory`, `caller`, or an adapter registered with `register_candidate_source`; unknown value raises |
| `NAN_PARALLEL_SOURCES` | `1` | fan-out width over candidate sources (`1` = the sequential loop); non-positive integers warn and take the sequential path |
| `NAN_RERANKER` | `provider` | `provider` or `maxsim`; unknown raises, and `maxsim` without `provider.token_vectors` warns and degrades |
| `NAN_EXPLAIN` | unset → off | **opt-in**: the literal `1` adds one `score_parts` object to every ranked `smart_search` result; anything else means off and nothing is raised |
| `NAN_TELEMETRY_PATH` | unset | **opt-in** runtime telemetry: every tool call appends one event to this JSONL path. Plugin setting `telemetryPath` |
| `NAN_TELEMETRY_MAX_BYTES` | `1048576` | rotate the live telemetry log to a dated sibling past this size. Plugin setting `telemetryMaxBytes` |
| `NAN_TELEMETRY_SAMPLE` | `1.0` | deterministic hash sampling probability in `[0, 1]`, read per call; unset, blank, invalid, non-finite or out-of-range means `1.0` (keep every event) without raising, and the bucket is a SHA-256 digest of the sampling key (`query` for `smart_search`, `obs:<id>` for `find_related`) applied before writing, so the default and legacy event shape are unchanged |
| `NAN_TELEMETRY_MODE` | unset | `test` tags events with `"test": true`; unset or any other value is a real call |
| `OPENAI_API_KEY` | unset | credential for `OpenAIProvider` |
| `OPENAI_BASE_URL` | `https://api.openai.com/v1` | `OpenAIProvider` base URL |
| `OPENAI_EMBED_MODEL` | `text-embedding-3-small` | `OpenAIProvider` embeddings model |
| `OPENAI_TIMEOUT` | `30` | `OpenAIProvider` per-request timeout, seconds |

### Tool loading and context mode

| Setting (JSON) | Env variable | Default | What it does |
|---|---|---|---|
| `enableSmartSearch` | `RHIZOMA_ENABLE_SMART_SEARCH` (legacy `JAI_CTX_ENABLE_SMART_SEARCH`) | enabled (`null` or absent) | `false` removes `smart_search` |
| `enableFindRelated` | `RHIZOMA_ENABLE_FIND_RELATED` (legacy `JAI_CTX_ENABLE_FIND_RELATED`) | enabled (`null` or absent) | `false` removes `find_related` |
| `rhizomaMode` (legacy `jaiContextMode`) | `RHIZOMA_MODE` (legacy `JAI_CTX_MODE`) | `read` | `read` delegates and writes nothing (no cache, sidecar or directory); `full` writes only its own wiki and provenance sidecars |
| `jaiWikiPath` | `RHIZOMA_WIKI_PATH` | `~/.engram/smart-retrieval/jai-context/wiki.json` | the note rows `full` writes |
| `jaiSidecarPath` | `RHIZOMA_SIDECAR_PATH` | `~/.engram/smart-retrieval/jai-context/provenance.json` | the provenance record `full` writes |

Tool switches accept `true`/`false`, `1`/`0`, `on`/`off`, `yes`/`no`; any other value keeps the tool **loaded** and prints a stderr warning naming the variable, the value and the default (a typo can never hide a tool). A non-boolean value in the settings file is rejected at load (`must be a boolean`). On the `mcp` transport the registration key is `rhizoma` (prefix `mcp__rhizoma__`) and `tools/list` returns only the enabled tools; a call to a disabled tool fails with an error naming the switch instead of running silently — `Tool 'find_related' is disabled. Set RHIZOMA_ENABLE_FIND_RELATED=true in the environment, or "enableFindRelated": true in the plugin settings file, to load it.`

`RHIZOMA_MODE` accepts only `read` and `full` (the legacy `JAI_CTX_MODE` is still read); any other value raises `ValueError` (in the settings file: `invalid value 'write'`), and in `read` mode `ingest_note()` and `record_invalidations()` raise `PermissionError` without creating anything. `full` never writes `engram.db`. The facade stays a side channel, never a result key: `context_links()` (backlinks and unlinked mentions of 3+ term subjects), `provenance(query_o_id)` (with `source_path` and both timestamps) and `record_invalidations()` (`supersedes: <id>` markers → `invalidations.json`, idempotent, never replacing another producer's entries). Two files derive from those paths and are not configured separately: `links.json` beside the notes and `invalidations.json` beside the provenance record (or wherever `NAN_INVALIDATIONS_PATH` points). `ingest_note(title, content)` is idempotent by title and SHA-256 of the content — re-ingesting the same note adds 0 rows and writes not a byte. No quality improvement is claimed: it is the same retriever behind a mode switch, and the goal is that `read` cannot have changed.

### Local embeddings, remote rerank

Each capability resolves its own endpoint, credential and model, so embeddings can run on a local OpenAI-compatible server while rerank stays remote — no code change, no default moved (the shipped install preset already does this for embeddings):

```bash
# Embeddings: the local omlx server — what settings.example.json ships
export RHIZOMA_EMBED_BASE_URL="http://127.0.0.1:8082/v1"
export RHIZOMA_EMBED_MODEL="Qwen3-Embedding-8B-4bit-DWQ"
export RHIZOMA_EMBED_API_KEY="<whatever key your local server expects>"

# Rerank: stays on NaN
export RHIZOMA_RERANK_BASE_URL="https://api.nan.builders/v1"
export RHIZOMA_RERANK_MODEL="rerank"
export RHIZOMA_RERANK_API_KEY="$(security find-generic-password -s NAN_KEY -w)"
```

The legacy `NAN_EMBED_*` / `NAN_RERANK_*` spellings keep working field by field. `RHIZOMA_TIMEOUT`, `RHIZOMA_MAX_RETRIES` and `RHIZOMA_MAX_RETRY_WAIT` stay shared (legacy `NAN_TIMEOUT` / `NAN_MAX_RETRIES` / `NAN_MAX_RETRY_WAIT`). The embedding cache follows the endpoint that produces the vectors (a new embed endpoint or model starts fresh entries; moving rerank leaves vectors valid), and the rerank score cache follows the rerank endpoint the other way round, per document: a repeat ask costs 0 requests and editing one candidate re-scores only the documents this query has never seen. The embed credential is what makes the provider usable: a rerank-only configuration runs the keyword fallback instead of failing every call. The embedding cache is a flat JSON snapshot below 64 vectors, then a JSONL journal (`embeddings.json.journal`, one appended `{"k": <key>, "v": <vector>}` line per vector) replayed over it and folded back by compaction; a half-written line is skipped and the journal alone is a complete cache. The rerank cache is its own versioned file (`{"version": 2, "entries": {...}}`); a file from an earlier shape is read as empty, not migrated. Nothing in either cache can fail a search. The embedding cache is derived RNA — content-addressed vectors invalidated by an embed model or endpoint change, rebuildable by recompute — and the shipped plugin preset persists it explicitly at `~/.engram/smart-retrieval/embeddings.json` with the rerank cache inheriting beside it. Observed local measurement on that preset: the first `smart_search` persisted 88 entries (+3.42 MB) and a repeat query was served entirely from cache — 39.0 s cold → 3.4 s warm.

### The same move from the plugin settings file

Through the plugin the split is installed in `~/.pi/agent/rhizoma.json` (env override `RHIZOMA_SETTINGS`, legacy `SMART_RETRIEVAL_SETTINGS`; legacy file chain `jai-context-retrieval.json` → `smart-retrieval.json`) instead of a shell profile. `tools/settings/settings_bridge.py` is the single schema and conversion — one variable per key, full mapping and validation rules in [tools/README.md](tools/README.md). An invalid endpoint (not `http(s)`, no host, or carrying user info) or a wrong type is refused at load with a `Validation Error` naming the setting. No credential belongs in the file: a credential-shaped key is rejected, keys come from the environment.

```text
provider→NAN_PROVIDER   fusion→NAN_FUSION   rerankDepth→NAN_RERANK_DEPTH   topK→NAN_TOP_K
cachePath→NAN_CACHE_PATH   rerankCachePath→NAN_RERANK_CACHE_PATH   engramDb→NAN_ENGRAM_DB
useEngramCandidates→NAN_USE_ENGRAM_CANDIDATES   telemetryPath→NAN_TELEMETRY_PATH
telemetryMaxBytes→NAN_TELEMETRY_MAX_BYTES   timeoutSeconds→NAN_TIMEOUT   maxRetries→NAN_MAX_RETRIES
embedBaseUrl→NAN_EMBED_BASE_URL   embedModel→NAN_EMBED_MODEL   embedInstruction→NAN_EMBED_INSTRUCTION
embedMaxChars→NAN_EMBED_MAX_CHARS   rerankBaseUrl→NAN_RERANK_BASE_URL   rerankModel→NAN_RERANK_MODEL
jaiProvider→RHIZOMA_PROVIDER   jaiEmbedBaseUrl→RHIZOMA_EMBED_BASE_URL   jaiEmbedModel→RHIZOMA_EMBED_MODEL
jaiRerankBaseUrl→RHIZOMA_RERANK_BASE_URL   jaiRerankModel→RHIZOMA_RERANK_MODEL
jaiTimeoutSeconds→RHIZOMA_TIMEOUT   jaiMaxRetries→RHIZOMA_MAX_RETRIES
jaiMaxRetryWaitSeconds→RHIZOMA_MAX_RETRY_WAIT   jaiStrict→RHIZOMA_STRICT
enableSmartSearch→RHIZOMA_ENABLE_SMART_SEARCH   enableFindRelated→RHIZOMA_ENABLE_FIND_RELATED
rhizomaMode→RHIZOMA_MODE   jaiContextMode→RHIZOMA_MODE   jaiWikiPath→RHIZOMA_WIKI_PATH   jaiSidecarPath→RHIZOMA_SIDECAR_PATH
localOnly→RHIZOMA_LOCAL_ONLY
```

Load the key from the OS keychain with `export NAN_API_KEY="$(security find-generic-password -s NAN_KEY -w)"` (or set `NAN_EMBED_API_KEY` / `NAN_RERANK_API_KEY` to give one capability its own credential). The module only reads variables from the environment; it never touches the keychain itself and never reads a credential from a settings file. A timeout is always set, because a hang is not graceful degradation.

## Graceful degradation

| Situation | `smart_search` | `find_related` |
|---|---|---|
| NaN available | candidates reordered by fusion, tiers from the score distribution | related memories with similarity; given only an `obs_id`, it resolves the observation and its pool from Engram itself |
| NaN unavailable | keyword order, `tier="keyword"`, `degraded_reason="no_semantic_provider"`, no network | `[]` — semantic-only, so the task is deferred, nothing is fetched, no error |
| provider errors / 429 after retries | keyword order plus `degraded_reason`; the full result contract still holds | `[]` plus `degraded_reason="provider_error"` and one logged line |
| no candidates / no content | `[]` | it fetches what is missing when given an `obs_id`; `[]` if the observation is unknown or the pool comes back empty — an empty result, never an error |
| Engram store unavailable or unreadable | an error string, returned by the tool | `[]` plus `degraded_reason="engram_unavailable"` and one logged line |
| Engram read fails (schema drift, corrupted store) | `[]` plus `degraded_reason="engram_read_failed"` and one logged line | `[]` plus `degraded_reason="engram_read_failed"` and one logged line |

Getting keyword results because no semantic provider could be reached is a **degradation and says so**. Asking for them on purpose (`RHIZOMA_PROVIDER=keyword` / `JAI_CTX_PROVIDER=keyword` / `NAN_PROVIDER=keyword`) is a choice and is not marked degraded. An empty `find_related` result, for any reason above, is not proof that nothing related exists. The table does not depend on the provider — "NaN" means "an embed credential is configured for whatever endpoint you named". A measurement run can turn the first two rows into errors with `RHIZOMA_STRICT=1` (legacy `JAI_CTX_STRICT=1` / `NAN_STRICT=1`), so an arm that never ranked cannot be recorded as a result. `.stats()` reports `total_calls`, `degraded_count` and `degradation_rate`, so silence is measurable.

## Runtime telemetry

Telemetry answers, from live use: *does it work?* (errors, fallbacks), *does it work well?* (empty-rate, score drift), *at what cost?* (latency). It is **opt-in and off by default**: nothing is written until you set `telemetryPath` in the settings file or `NAN_TELEMETRY_PATH` in the environment. One JSON event per tool call:

```json
{"ts":"2026-11-30T20:24:05Z","tool":"smart_search","query":"engram benchmark",
 "source":"engram_db","n_candidates":12,"n_results":5,"top_score":0.83,
 "tiers":{"strong":2,"weak":3},"provider":"nan","degraded":false,
 "degraded_reason":null,"latency_ms":412.0}
```

Contract: never raises (a telemetry failure can never break retrieval), self-rotates at 1 MiB, stores the query text truncated to 200 characters. Both transports (native bridge and MCP server) run through one shared execution path, so events cannot drift between them.

### Optional quality fields (schema version 2)

An event may also carry the decision that produced it. These fields are **optional and versioned**: a call that supplies none writes exactly the key set above, an old event stays readable, and a reader that ignores the new keys keeps working.

| Field | Accepted values | Where it comes from |
| --- | --- | --- |
| `schema_version` | `2` | stamped only when another field in this table is written |
| `strategy` | `KeywordOnly`, `HybridWeighted`, `RRF`, `TemporalRerank`, `GraphExpansion`, `CandidateExpansion`, `Gated` | the plan the retriever was built from |
| `fusion_name` | one printable line, ≤ 80 chars | the fusion object's own `name()` |
| `rule_id` | `R0`..`R8`, `explicit` | the rule table (`src/gating.py`); `explicit` when the environment named the strategy |
| `outcome` | `ok`, `empty`, `degraded` | measured on that call |
| `rerank_calls`, `cache_hits`, `tokens_in`, `tokens_out` | non-negative integers | only when the provider reports them — never estimated |

`EXTRA_FIELDS` in `src/telemetry.py` is the closed vocabulary: a value outside it drops that one field and leaves the rest of the event intact, and a measured base field always wins over an extra of the same name. Only `smart_search` supplies them today; a `find_related` event keeps its previous key set, and `tokens_in` / `tokens_out` stay absent because no provider on this build reports usage. A routed event therefore carries, next to the legacy fields, `{"schema_version":2,"strategy":"RRF","fusion_name":"RRF(k=60)","rule_id":"R3","outcome":"ok"}`.

### Test vs real calls

Every event carries a `test` boolean read from `NAN_TELEMETRY_MODE` at call time: `test` (case-insensitive) → `"test": true` for harness, bench and manual trial calls; unset or any other value → `"test": false`. `tools/mcp/test_mcp.py` sets test mode itself, so harness runs never pollute the real log. Old events written before this field existed are treated as real.

Inspect and maintain it with the repo tool — local material: `tools/telemetry/` is git-ignored and never versioned, so it exists on this machine only. `report` and `queries` describe **real events only** by default, so the production picture is never diluted by harness runs:

```bash
python3 tools/telemetry/telemetry_tool.py report                    # health over real calls (real/test split + per-tool breakdown)
python3 tools/telemetry/telemetry_tool.py report --include-test     # fold test-tagged calls back in
python3 tools/telemetry/telemetry_tool.py queries                   # miss mining over real calls, every tool
python3 tools/telemetry/telemetry_tool.py queries --test            # miss mining over test calls only
python3 tools/telemetry/telemetry_tool.py paths                     # every telemetry file, with sizes
python3 tools/telemetry/telemetry_tool.py compact                   # dated compressed archive + truncate + purge
python3 tools/telemetry/telemetry_tool.py prune --test              # preview: drop the test-tagged events
python3 tools/telemetry/telemetry_tool.py prune --test --yes        # apply: remove test events from the live log
python3 tools/telemetry/telemetry_tool.py purge --yes               # remove every telemetry file
```

`report` ends with one line per tool — calls, empty rate, degraded rate and p95 latency — so a healthy `smart_search` cannot mask a `find_related` that returns nothing; `telemetry.report_stats` groups the same selection by `strategy` in `by_strategy` (calls, empty and degraded counts, average latency and top score per strategy; unlabelled events land in `unknown`, so buckets add up to `total_calls`). `queries` lists groups for **every** tool: columns `tool`, `calls`, `empty`, `degr`, `avg_ms`, and the group text (the query for `smart_search`, `obs:<id>` for `find_related`). `prune` rewrites the live log in place dropping events matched by any filter (OR semantics: `--test`, `--query SUBSTR`, `--obs-id ID`, `--before YYYY-MM-DD`), previewing without `--yes`; non-JSON lines are preserved verbatim. `compact` archives the live log into `events.compact.<date>.jsonl`, truncates it, and deletes archives older than `--keep-days` (default 30).

### Reviewing it

`telemetry-review` is an agent skill (LLM-first) encoding the evidence-driven loop: read `report`/`queries`, classify misses (corpus gap vs candidate generation vs ranking), then accept, maintain, or propose a change validated against the bench. Ask any session in this repo to "revisar telemetría" or "telemetry review" to run it. The skill lives at `.agents/skills/telemetry-review/` beside `.agents/skills/rhizoma-master/` — local, git-ignored material (`.agents/*` is never committed): `./install.sh` installs the repository skills into `~/.agents/skills/`, where Pi and Gentle Shell load them, and `python3 tools/settings/sync_installed_extension.py` keeps those installed copies in sync.

## Benchmarks

Measured, not claimed. `bench/` is the in-repo lab — 70 Engram-style memories, with every arm ranking **the same candidate pool** from the same inputs. The published tables below are the **79-query measurement record** — 25 lexical / 25 paraphrase / 25 conceptual plus the 4 judged scenarios (duplicadas, temporal, contradictorias, abstention), `bench/results/latest.md`, written by `run_benchmark.py --allow-long-run` (`generated_at 2026-12-18T22:57:31+0100`). It supersedes the earlier committed 75-query record, which is kept as history and is no longer a current result. One recorded error belongs to this run: the `engram+pipeline` arm lost one conceptual query (`RemoteDisconnected: Remote end closed connection without response`), so that arm is scored over **78** queries while the other four are scored over 79; `throttling.total` and `degraded.total` are both 0. The full record with method, error bars, caveats and per-test evidence lives in the local (untracked) `docs/benchmark.md`; the lab's own rules and options are in [bench/README.md](bench/README.md). Its §11 adds the permanent evaluation metrics (tokens consumed, irrelevant injected, missed) and the linear-scan scaling measurement, §12 records the own long-horizon conversational memory scenario (`bench/memory_eval.py` — LongMemEval-inspired, deterministic, offline, no external dataset and no comparative percentage claims), and §13 records the measured evidence for the observational reflection/dreaming pass (`bench/reflection_eval.py` — resolution accuracy, idempotency, provenance and history retention, offline and deterministic), and §14 records the measured before/after of the obsolete-recovery ranking fix (keyword path: `current_fact_hit@1` 0.0 → 1.0, `obsolete_recovered@1` 1.0 → 0.0; superseded records are scored, never deleted); §15–§19 add the self-improvement wave's instruments and measurements — metamorphic relations 6/6 (`bench/metamorphic_eval.py`), seeded AST mutation scores with Wilson CIs (`bench/mutation_check.py`), paired bootstrap/permutation comparison (`bench/stats_compare.py`), LongMemEval-shaped ability slices with abstention (`bench/memory_eval.py`) and the defect-seeded regression bank at detection rate 1.0 (`bench/defect_bank.py`); §20–§26 record the brain-memory wave's own-scenario slices (`bench/memory_eval.py` gains the `calibration`, `prospective`, `procedural`, `retention`, `activation`, `schema`, `transactive` and `executive` keys; `bench/reflection_eval.py` gains the affective slice), the GPUI crate `rhizoma-view` (`gpui-memory-view/` — offline `cargo test --offline` 41 passed, 0 warnings) and its stdlib Python exporter, the local omlx install preset, the storage/memory audit verdict, and the memory-OS wave (durable manager ledger, episodic persistence, opt-in scope guard, A2A envelope, backup/restore), and §27 the product-scale wave — the product CLI (`jai-ctx`, renamed `rhiz` in the Rhizoma rebrand), the six-tool MCP surface, the measured scaling curve to 64 000 documents with the verdict update, and the exact keyword index benchmark (`bench/keyword_index_bench.py`, whose recorded 16 000-doc p95 anomaly §28 eliminates); and §28 the improvement pass — the keyword-index top-k partial-selection optimization (the 16 000-doc p95 anomaly eliminated: index p95 2.0 ms vs exhaustive 115.6 ms at 16 000) and the mutation harness fix with re-measured survivor coverage (`context_builder` 1.0; `candidate_store` 0.917 with one documented genuine equivalent mutant); and §29 the keyword-index opt-in integration — the index wired into the keyword branch behind the explicit `keyword_index=True` flag (default off, shipped path byte-for-byte unchanged), byte-identical parity proven by 15 differential tests, ranking speedup 2.0–2.6x with the end-to-end gain (~1.1x) honestly diluted by the shared candidate build; and §30 the 79-query publishing run that produced the current published record; the figures, the adopt/adapt/defer decisions and the honest caveats are mapped in [design/audit-integration.md](design/audit-integration.md). Regenerate everything with one command:

```bash
export NAN_API_KEY="$(security find-generic-password -s NAN_KEY -w)"   # optional
python3 bench/run_benchmark.py        # full run: publishes the evidence below
python3 bench/make_charts.py          # rebuilds the SVGs from bench/results/summary.json
python3 bench/audit_queries.py        # proves paraphrases share no content word
```

**Two embedding endpoints in one run** — a second endpoint measures both semantic arms in one session with mean/p50/p95 latency ([how](bench/README.md#two-embedding-endpoints-in-one-run)):

```bash
export NAN_API_KEY="$(security find-generic-password -s NAN_KEY -w)"   # rerank stays here
python3 bench/run_benchmark.py --embed-base-url-b http://localhost:<port>/v1 --embed-model-b <model>
```

Those flags fall back to the benchmark-only variables in [Settings](#settings); the provider never reads them, and without one declared the run is byte-for-byte the run above.

![Retrieval ablation](bench/results/ablation.svg)

### What each piece is for

No piece replaces another. Same 79 queries (78 for `engram+pipeline`, one recorded error above), same candidate pool, so the only difference is the route:

| Route | recall@1 | recall@5 | recall@10 | MRR@10 | nDCG@5 | Reach for it when |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| `keyword` — stdlib fallback | 0.430 | 0.570 | 0.601 | 0.580 | 0.541 | latency matters more than recall, or no key is available |
| `engram` — Engram's own FTS5 | 0.443 | 0.595 | 0.646 | 0.611 | 0.565 | you want Engram's ranking untouched |
| `engram+vectors` — Engram recall, embeddings re-rank | 0.456 | 0.601 | 0.665 | 0.618 | 0.574 | a cheap boost without paying for rerank |
| `engram+pipeline` — Engram recall, full pipeline | 0.506 | 0.635 | 0.660 | 0.669 | 0.616 | you must keep Engram as the first stage (78 queries — one recorded error) |
| `semantic` — embeddings rank the whole corpus | 0.665 | 0.873 | 0.937 | 0.874 | 0.824 | recall matters and the corpus fits in memory |

Paired bootstrap intervals belong to the superseded 75-query record (`semantic` against `keyword`, 10,000 resamples, 95% CI), kept as history only and **never as a current result**: recall@1 +0.240 ± 0.097, recall@5 +0.281 ± 0.107, nDCG@5 +0.269 ± 0.095. This 79-query publishing run is a single run, not a paired comparison, and no quality-gain claim is made from it.

**The one number that decides the route:** Engram's first stage puts at least one relevant memory in its top 40 for **72%** of queries (reachability@40 0.722, recall@40 0.671). Any reranker stacked on top inherits that ceiling — it cannot promote what was never returned. So: corpus fits in memory and recall is the goal → let embeddings rank everything; corpus is large or Engram is the system of record → let Engram recall and let the pipeline order what it returns. Both routes are shipped, and which one runs is a setting.

**recall@5 by query class** (same run): paraphrase is **0.040** (keyword) vs **0.920** (semantic, full corpus); lexical is 0.980 (keyword) vs 1.000 (semantic); conceptual is 0.660 keyword, 0.720 semantic and 0.708 `engram+pipeline` — reported as observed in `bench/results/latest.md`, with no stable claim made in either direction.

### Which fusion, and when

Every strategy is selectable (`--fusion`, or the `fusion` setting):

| Fusion | recall@1 | recall@5 | recall@10 | Shape of the job |
| :--- | ---: | ---: | ---: | :--- |
| weighted (default) | 0.600 | 0.787 | 0.860 | you trust both scores and want the top of the list right |
| rrf (k=60) | 0.473 | 0.647 | **0.887** | you read a wide window and only need the target somewhere near the top |
| gated | 0.460 | 0.607 | 0.707 | kept because it was measured; it did not pay off here |
| keyword only (`--fusion keyword`) | 0.420 | 0.560 | 0.620 | no semantic provider at all |

`rrf` gives up the headline metrics and takes recall@10: it ignores score magnitudes, which carry signal at this corpus size — on a corpus where scores are poorly calibrated, the rank-based route is the sensible one.

**Headline numbers:** the shipped configuration (with the query instruction) scores recall@1 **0.620** vs **0.467** without it, at no extra request or latency; with the reranker in the loop the instruction is worth **+0.020** recall@1, not +0.153 (the reranker absorbs it; paraphrase recall@5 **+0.120**). A larger embedder costs **5.6x** (7.9 s vs 1.4 s for 20 documents / 8 227 words) for **+0.027** recall@1, and the local embedder is a quality wash at p50 469 ms vs 919 ms (p95 4.2 s vs 11.1 s). A repeat rerank ask costs **0** requests instead of 1 (cold ask: 7 s median, 18.9 s max), and one new vector costs one appended line (**820 bytes** at 200 stored vectors, **707 bytes** at 800) instead of a whole-file rewrite (**290 KB** / **1.16 MB**).

### Optional capabilities

Each is off by default or library-only, adds no dependency, and leaves the ten-key result contract frozen. Evidence and per-unit caveats are in the local `docs/benchmark.md`.

- **Plan and per-query routing** — `gating.decide_plan(features, top_k)` walks `ROUTER_RULES` in order, first true rule wins: `R0` no semantic provider → `KeywordOnly`; `R1` identifier without a definition particle → `KeywordOnly`; `R2` temporal cue with timestamp metadata → `TemporalRerank`; `R3` relational cue with a graph provider → `GraphExpansion`; `R4` breadth cue → `CandidateExpansion`; `R5` definition intent → `HybridWeighted`; `R6` ambiguity → `HybridWeighted`; `R7` `top_k ≥ 20` → `RRF`; `R8` fallback → `HybridWeighted`. `NAN_ROUTER=on` runs the analyser (`src/query_features.py`, `src/gating.py`) per query: 5/5 reference queries decide their designed rule and the chosen fusion changes the order on a fixed pool; no recall claim. `gated` is explicit only, and no rerank saving is claimed (a strategy only changes fusion).
- **Normalising fusions** — `ConvexFusion` / `LogOddsFusion` (min-max per query / logistic of the pool-standardised score) put the three signals on one scale before the weighted sum; library-only (`--fusion` does not accept `convex`/`logodds`) and not yet measured, so "normalising helps" is unmeasured.
- **Semantic candidate deduplication** — `dedup.SemanticDedup` after fusion and before tiers: normalized-token shingles, `hashlib` MinHash (stable across `PYTHONHASHSEED`), banded LSH, explicit Jaccard cut (`NAN_DEDUP_THRESHOLD`, default 0.8); highest `hybrid_score` survives, suppression only. Synthetic pool: 8 → 7 candidates at 0.8 (`0.875` pair collapses, `0.762` pair stays), five repeat runs agree. No ranking-quality claim.
- **Contradiction detection by bi-temporal invalidation** — `contradiction.InvalidationStage` reads `invalidations.json` once per search and scores an invalidated memory `0.0` (never deletes it, never writes the store), on the semantic and the keyword branch alike; the `ContextRetrieval` facade wires its recorded sidecar into the default retriever it constructs, so `record_invalidations()` output actually reaches retrieval: closed `VERDICTS` (`complementary`, `contradiction`, `duplicate`, `temporal_change`, `unknown`) and a `(subject_key, slot)` predicate key over `endpoint`, `language`, `path`, `version`. The reference pair `trabaja con Python` / `ha migrado … a TypeScript` is a `temporal_change`, not a contradiction. `record_invalidations()` is the explicit producer (`supersedes: <id>` markers). No recall claim on the published corpus.
- **Temporal relevance from the store's own timestamps** — `EngramSource.candidates` projects `created_at` and, when the schema declares it, `updated_at` into a `_temporal` view that `MemoryFactors.boost` reads through an injectable clock (`updated_at or created_at`, 30-day half-life); the prefix is dropped before the contract is merged. Measured: boost `1.0` → `0.0315` on stored rows, and a 400-day-old top match drops behind a 2-day-old one. Since T22 the keyword branch also breaks score ties toward the more recent record read from the same temporal view (rows without dates keep arrival order) — measured before/after in `docs/benchmark.md` §14. Ordering only.
- **Abstention on zero-overlap queries** — the keyword branch returns an empty ranking when no candidate shares a query token with the question (T30: scored-candidates-only rule; unscored pools are unchanged). Measured on the own scenario's abstention slice: `abstention_rate` 1.0 over 6 queries and `strict_empty_ranking_rate` 0.0 → 1.0. An empty ranking here is abstention, not a failure, and nothing is claimed on the published corpus.
- **Late interaction (MaxSim)** — `late_interaction.maxsim` implements the ColBERT score in the standard library over caller-supplied token vectors (`NAN_RERANKER=maxsim`, only when the provider declares `token_vectors`, else warns and degrades); the `late-interaction` extra is declared and empty. Synthetic ordering only — **no trained model, no benchmark, no quality claim**.
- **Interchangeable candidate stores** — `candidate_store.CandidateStore` is the seam (`engram` delegating to `EngramSource`, `memory`, `caller`, or a registered adapter via `NAN_CANDIDATE_SOURCE`): same candidates and scores across stores, no mandatory vector database, nothing optional imported at load (`OPTIONAL_VECTOR_MODULES` is pinned by a test). Read-only adapters refuse writes; unknown names raise out of the tool call.
- **Parallel source fan-out** — `parallel.parallel_search` returns one `SourceResult` per source in **declaration order** (`status` `ok` / `error` / `timeout` / `cancelled`), with the deadline belonging to the fan-out; `NAN_PARALLEL_SOURCES=1` creates no thread. Synthetic scheduling only (0.20/0.02/0.10 s sources: 331.4 ms sequential vs 202.8 ms with 2 workers); nothing in the MCP transport calls it yet.
- **Memory relations** — `memory_graph.MemoryGraph` is a `sqlite3` sidecar with closed vocabularies; injecting `relationships=` gives `find_related` one budgeted hop (`weight ≥ 0.5`, ≤ 3 per direct fact, ≤ 2·top_k total) without dropping or reordering the direct prefix and without adding a result key (attribution travels in `related_diagnostics["expansion"]`). Scratch fixture: **+1** / **+2** items, `+0.080 ms` median; relations are curated, never inferred.
- **Optional score explanation** — with `export NAN_EXPLAIN=1` each ranked `smart_search` result grows one `score_parts` object (`keyword`, `semantic`, `rerank`, `fusion`, `memory_boost`, `invalidation`, `hybrid`), where `fusion` is the fusion stage's output before the multipliers and `hybrid = fusion × memory_boost × invalidation`. Numbers already computed only — no raw query, no credential; unset or any value but `1` leaves the ten contract keys untouched.
- **Durable memory lifecycle (memory-OS wave)** — `MemoryManager` and the episodic adapter persist behind an explicit opt-in `path=`: versioned deterministic JSON, atomic replace after every mutation, create-on-write, loud on corrupt / unknown-version / wrong-shape files; inert when no path is given. Measured: restart fidelity 34/34 exact values, consolidation idempotent across restart, and episodic consolidation across restart without re-seed (2/2 episodes, 1/1 consolidated record exact, provenance 2/2, duplicates 0).
- **Opt-in scope-enforcement guard** — `memory_scope_guard.GuardedCandidateSource` wraps a registered candidate source and enforces the scope filter at the storage boundary (deny-unscoped default, `ScopeViolationError` on violations). Measured on the seeded scenario: raw 12/12 candidates vs guarded 3/12, denied 9, 0 leaks. Opt-in with documented limits — never a silent leak.
- **A2A portable memory envelope** — `memory_envelope` exports and imports scoped records (`envelope_version` 1, closed vocabularies, scope travels) with loud validation and an append-only merge (`MergeReport`). Transport is not auth: no network, no signing, no encryption.
- **Backup/restore + sidecar migration** — `memory_backup` produces deterministic, byte-identical zip bundles (`manifest.json`, `bundle_version` 1, per-file sha256/kind/recorded version), inspects them, restores in two validated phases, refuses overwrite by naming the file, and `migrate_sidecar` refuses unknown sidecar versions loudly. Measured: 4/4 sidecars checksum-exact across restore, repeat restore refused, overwrite 4/4 byte-equal.
- **Exact keyword index (opt-in)** — `src/keyword_index.py`: a token→posting inverted index whose scores are exactly the shipped `keyword_score` (bit-for-bit, pinned by the keyword-index tests — 34 collected, 58 with the packaging pins), ordered by score, recency then id; search selects top-k partially (threshold min-heap + `heapq.nsmallest`, `5009b81`) instead of sorting the full hit set; derived RNA — no persistence, rebuildable from the corpus. **Wired into the keyword branch behind the explicit opt-in flag** (`de8b26a`): `SmartRetrieval(keyword_index=True)` / `ContextRetrieval(keyword_index=True)`, default off leaving the shipped path byte-for-byte unchanged, byte-identical parity proven by 15 differential tests. Measured (`bench/keyword_index_bench.py`, seed 42): exact top-k equality at all six sizes 500–64 000; after the top-k optimization the p50 speedup is 60.5x at 500 docs, up to 81.6x at 8 000 and 65.8x at 64 000, and the previously recorded 16 000-doc p95 anomaly is eliminated (index p95 2.0 ms vs exhaustive 115.6 ms at 16 000); at the retrieval level the ranking arm speeds up 2.0–2.6x while the end-to-end gain (~1.1x) is diluted by the shared full-corpus candidate build the index does not replace; the residual 64 000 p95 is an intermittent GC/allocation pause in the bench process, not algorithmic. Qdrant-class vector backends stay deferred unless a semantic ANN bottleneck is measured (`docs/benchmark.md` §27–§29).

The fresh-install embedding preset (local omlx) is a settings-file artifact, not a capability
above: `pi/rhizoma/settings.example.json` (local endpoint, model and query instruction),
described in [Install](#install) and [Settings](#settings) — the code default endpoint and the
legacy `NAN_*` chain are unchanged.

## Design

Small composable pieces, each independently testable:

| Piece | File | What it does |
| :--- | :--- | :--- |
| `SmartRetrieval` | `src/rhizoma_core.py` | public API; wires the pieces below (the legacy import `smart_retrieval` stays as a re-export shim) |
| `Provider` | `src/providers.py` | `embed()` / `rerank()` / `is_available()` / `name()`; NaN, Keyword, OpenAI |
| `EmbeddingStore` | `src/stores.py` | content-hash vector cache; a warm store never re-embeds, and a new vector is one appended journal line instead of a rewrite of everything already stored |
| `RerankStore` | `src/stores.py` | content-hash score cache, per document; a warm store re-reranks only the documents a query has never seen |
| `Fusion` | `src/fusion.py` | `WeightedFusion` (default), `RRFFusion`, `GatedFusion`, plus the normalising `ConvexFusion` / `LogOddsFusion` and their `normalize_convex` / `normalize_logodds` primitives |
| `SemanticDedup` | `src/dedup.py` | opt-in near-duplicate collapse after fusion: normalized-token shingles, `hashlib` MinHash, banded LSH and an explicit Jaccard cut; the highest `hybrid_score` survives |
| `contradiction` | `src/contradiction.py` | opt-in bi-temporal invalidation: closed `VERDICTS`, a `(subject_key, slot)` predicate key over four functional slots, the `invalidations.json` sidecar and a stage that scores an invalidated memory `0.0` |
| `MemoryGraph` | `src/memory_graph.py` | opt-in relationship sidecar: one `sqlite3` `relations` table indexed by both ends, closed entity and relation vocabularies, and one budgeted expansion hop (`weight >= 0.5`, `3` per fact, `2·top_k` total) that `find_related` appends after its direct neighbours; no graph database, no dependency |
| `LateInteractionReranker` | `src/late_interaction.py` | optional MaxSim rerank over caller-supplied token vectors: stdlib arithmetic only, `NAN_RERANKER=provider` by default, activated only when a provider declares `token_vectors` |
| `QueryFeatures` / `RuleRouter` | `src/query_features.py` | opt-in per-query routing (`NAN_ROUTER`): stdlib regex and word counting turn a query into the signals the `R0`..`R8` table reads, so one query carries one `rule_id` and one strategy |
| `Candidate` / `CandidateStore` | `src/candidate_store.py` | the candidate-source seam: `engram` (delegates to `EngramSource`, read-only), `memory` and `caller`, selected by `NAN_CANDIDATE_SOURCE` with `engram` by default; no vector DB, nothing optional imported at load |
| Tiering | `src/tiering.py` | `smart`/`soft`/`weak` from the per-query score distribution |
| `MemoryFactors` | `src/memory.py` | optional recency decay and trust weighting; the instant comes from the candidate's `_temporal` view (`updated_at` first) through an injectable clock |
| `EngramSource` | `src/sources.py` | read-only access to `~/.engram/engram.db`; projects `created_at`/`updated_at` into `TemporalFields` when the schema declares them |
| `ContextRetrieval` | `src/rhizoma.py` | the context memory/wiki facade (legacy imports `jai_context_retrieval` / `smart_retrieval` stay as shims): delegates both tools unchanged and adds `RHIZOMA_MODE=read` (default, writes nothing) / `full` (writes only its own wiki and provenance sidecars), `context(query, max_tokens, scope, top_k)` for the token-budgeted bundle, and three side channels: `provenance()` (with `source_path` and both timestamps), `context_links()` (backlinks and 3+ term unlinked mentions) and `record_invalidations()` (`supersedes: <id>` markers → `invalidations.json`) |
| `ContextBuilder` | `src/context_builder.py` | token-budgeted, priority-ordered context assembly: sections ordered by relevance, trust and recency, deduplicated by id and content, packed into a strict `max_tokens` budget; stdlib token heuristic by default, injectable `token_counter` for a real tokenizer |
| `MemoryManager` | `src/memory_manager.py` | the lifecycle owner over the L0–L5 adapters: `save`/`update`/`delete`/`read` on an ownership ledger with a decision log, `consolidate(episode_keys)` turning episodes into durable records with provenance, and `apply_reflection(report)` persisting a dreaming-pass report through the same lifecycle rules — deterministic and idempotent; with an explicit opt-in `path=`, a durable versioned ledger that survives restarts (atomic replace, loud on corrupt/unknown-version/wrong-shape) |
| `memory_reflection` | `src/memory_reflection.py` | the explicit "dreaming" pass: `reflect(episodes, current_records, extractor=None, now=None)` classifies candidate records through `contradiction` plus temporal information and resolves them — promote, skip, merge, supersede or flag for human review; provenance kept, original traces never modified, no scheduler — and `MemoryManager.apply_reflection(report)` persists a report through the lifecycle rules |
| MCP server | `tools/mcp/rhizoma_mcp.py` | stdio server exposing the retrieval tools to Pi / Gentle Shell, plus the three pure read-only memory-OS curation tools (`prospective_due`, `transactive_who_knows`, `schema_derive`); the curation tools have no switch and are always published. The legacy path `tools/mcp/jai_context_retrieval_mcp.py` stays as a compatibility shim |
| Brain-memory wave modules | `src/memory_prospective.py`, `src/memory_procedural.py`, `src/memory_retention.py`, `src/memory_activation.py`, `src/memory_schema.py`, `src/memory_transactive.py`, `src/metamemory.py` | prospective intentions with time/event triggers, procedural steps with success feedback, append-only retention (never physical deletion), opt-in spreading activation over `MemoryGraph`, deterministic schema gists, read-only transactive who-knows-what index, metamemory confidence — all stdlib-only, inert by default, measured in the local record §20–§21 |
| Memory-view exporter + crate | `src/memory_view_export.py`, `gpui-memory-view/` | the stdlib Python exporter producing the `rhizoma-view/1` JSON schema (canonical ordering, atomic write, loud validation; the reader still accepts the legacy `jai-memory-view/1`) and the Rust GPUI crate `rhizoma-view` (lib `rhizoma_view`, demo binary `memory-view-demo`): read-only native-canvas memory view, offline, no webview |
| Memory-OS wave modules | `src/memory_scope_guard.py`, `src/memory_envelope.py`, `src/memory_backup.py` | opt-in scope-enforcement guard at the storage boundary, A2A portable memory envelope (loud validation, append-only merge), deterministic backup/restore bundles + sidecar version migration |
| Identity + ontology layers | `src/memory_identity.py`, `src/memory_ontology.py` | canonical entity identity (NFKC → casefold → whitespace-trim canonical keys, aliases, deterministic resolution and merge with `IdentityConflictError`; `canonicalize_key`/`canonicalize_relation_record` resolve-only canonicalization of entity keys and relation records) and a typed ontology (types with multiple inheritance, reflexive/transitive `is_subtype`, deterministic `types_in_order`, predicates with domain/range/symmetric/inverse/transitive, `validate_relation` — `True` or loud `OntologyValidationError`, typed `RelationRecord`s via `build_relation_record`/`read_relation_record`, JSON-safe deterministic `to_dict`/`from_dict`) — both stdlib-only, in-memory, inert by default, joining the layer stack only via explicit `register_adapter`; the opt-in composition is pinned by `tests/test_identity_ontology_wiring.py` |
| Integration guide | `design/integration-guide.md` | tracked adoption/extension guide: product surfaces (library, `rhiz` CLI with legacy `jai-ctx`, MCP, Pi, GPUI view, envelope), adoption recipes, extension points and the compatibility guarantees |
| LTS validation | `design/lts-validation.md` | LTS validation: gates, observed results and verdict |
| Efficiency profile | `design/efficiency.md` | tracked efficiency record: Big-O profile of the hot paths with `path:line` citations, measured `bench/efficiency_bench.py` numbers (own-scenario), the telemetry record and efficient-usage guidance |

`SMART_THRESHOLD` / `SOFT_THRESHOLD` still exist as constructor arguments so existing callers keep working, but they are **deprecated and unused**: a fixed absolute cut is exactly the failure mode the per-query tiering replaced, and setting them changes nothing. Deliberate non-goals are the ones in [How it fits together](#how-it-fits-together), and no required dependency at any scale — the `openai` SDK is optional because the fallback is pure standard library.

## Composition surface: layered memory, wiki form, graph ports

Opt-in, stdlib-only modules extend the retriever without touching its result contract. All are inert by default: with no env set, nothing is resolved, written or imported into a search path. `dependencies = []` is unchanged, the keyword fallback still needs no API key, and no quality number is claimed.

| Module | Surface | Env knob |
| --- | --- | --- |
| `src/memory_stack.py` | `MemoryPort` (structural: `name`, `read`, `write`), `LAYER_ORDER` (`l1`, `l2`, `ram`, `gpu`, `disk`), `register_adapter` / `resolve_adapter` / `configured_adapters`, `MemoryStack` / `stack_from_env`; plus the functional memory levels `FUNCTIONAL_LEVELS` — L0–L5 (`working`, `short_term`, `long_term`, `knowledge`, `episodic`, `relational`) stdlib adapters, disjoint from `LAYER_ORDER` and composed by `MemoryManager` | `RHIZOMA_MEMORY_LAYERS` (legacy `JAI_CTX_MEMORY_LAYERS`): comma-separated layer names; blank, `off` or `-` means an empty stack; duplicates keep their first occurrence; an unknown name raises `ValueError` |
| `src/memory_identity.py` | canonical entity identity: `canonical_key` (NFKC → casefold → whitespace trim/collapse, idempotent and deterministic), `EntityIdentity`, `IdentityRegistry` (`register`/`resolve`/`aliases_of`/`merge`; `IdentityConflictError` before any mutation on a silent rebind), resolve-only canonicalization (`canonicalize_key`, `canonicalize_relation_record` — a new record with canonical entity keys, input untouched, registry never mutated) , `IdentityLayerAdapter` — a structural `MemoryPort` carrying identity records as `Observation`s, in-memory only, canonicalizing relation records on `write` only when a registry is injected explicitly — and `IdentityGraphPort` (`8a92bf5`): an opt-in structural decorator wrapping any `GraphPort` with an `IdentityRegistry`, canonicalizing query inputs (`neighbours` node, `traverse` start) and returned edge endpoints / reached node ids through the registry (unknown surface forms normalized, never registered; non-string ids pass through unchanged; edge `kind`/`weight` exact in new edge objects), resolve-only, stdlib-only, no runtime import of `graph_ports` | none — inert by default; joins the stack only via an explicit `register_adapter("identity", adapter)`; `IdentityGraphPort` joins a caller's graph path only via explicit construction |
| `src/memory_ontology.py` | typed ontology: `OntologySchema` (types with multiple inheritance, reflexive/transitive `is_subtype`, deterministic `types_in_order`, predicates with domain/range/symmetric/inverse/transitive, `validate_relation` returning `True` or raising `OntologyValidationError`, JSON-safe deterministic `to_dict`/`from_dict`), typed relation records (`build_relation_record`/`RelationRecord`/`read_relation_record` — the `Observation` contract by value plus the typed payload) and `OntologyLayerAdapter` — a structural `MemoryPort`, in-memory only, with `snapshot()`; `write` validates every `RelationRecord` through `validate_relation` before the first store (batch-atomic; invalid records never stored) | none — inert by default; joins the stack only via an explicit `register_adapter("ontology", adapter)` |
| `src/wiki_form.py` | Markdown `[[wikilinks]]` + backlinks as a neutral interchange format: `extract_wikilinks`, `emit_wikilink`, `derive_backlinks`, `LintReport` / `lint`, `ContextDelta` / `capture` / `apply_deltas` / `digest`, `index_md` / `log_md`, `write_index` / `append_log` | `RHIZOMA_WIKI_DIR` (legacy `JAI_CTX_WIKI_DIR`; default `~/.jai-context/wiki`): deltas are append-only, deterministic and idempotent — never a monolithic rewrite |
| `src/graph_ports.py` | `GraphPort`, `InMemoryGraphAdapter`, `SqliteCTEAdapter` (stdlib `sqlite3` recursive CTE, cycle-safe, budgeted; read-only never creates or writes), `adapt_relations`, `register_graph_adapter` / `resolve_graph_adapter` / `configured_graph_adapter` | `RHIZOMA_GRAPH_ADAPTER` (legacy `JAI_CTX_GRAPH_ADAPTER`): blank, `off` or `-` resolves to `None`; an unknown name raises `ValueError` |

`ExpandPortAdapter(port, depth=1)` (`src/graph_ports.py`) is the **opt-in** bridge to `SmartRetrieval(relationships=...)`: it satisfies `relationships.expand(facts)` over `port.traverse` and is never wired by default — `depth=1` reproduces the one-hop semantics, `depth>1` is an explicit caller choice.

The memory-lifecycle modules sit on the same seam: `MemoryManager` owns what is saved, updated, deleted and kept across the L0–L5 levels and consolidates episodes into durable records; `memory_reflection.reflect` is the explicit observational pass that promotes, merges, supersedes or flags candidate records from episodic traces (the extractor is injectable — the library never depends on a model — and the host owns the writes and any scheduling); `context_builder.build_context` packs ranked results into the definitive token-budgeted context. All three are explicit callable steps: no scheduler, no daemon, no background worker.

The layer names' brain analogy is a metaphor for orientation, never a biological claim. **Local Neo4j is supported as an opt-in adapter**: `src/neo4j_port.py` exposes a `neo4j`-named `GraphPort` that a caller registers explicitly with `register_neo4j_adapter()`; the default registry stays stdlib-only, `dependencies = []` is unchanged, and the driver is imported lazily on first query. See [design/neo4j-local-support.md](design/neo4j-local-support.md).

## Tests

```bash
.venv/bin/python -m pytest
```

**2666 passed, 197 subtests passed.** That is the full suite: `pyproject.toml` `testpaths` includes `tests`, `tools` and `bench`. (previous record 2658 at `183f982`, kept as history; the efficiency-pass commits `01a89ad` and `2931a23` added the +8). The suite runs with **no** `NAN_API_KEY` set — the KeywordProvider path is fully covered. Packaging is pinned by test: `tests/test_packaging.py` asserts every `src/` module is registered in `py-modules` (no stale entries), `provider_config` ships, and `dependencies = []`. The offline integration scenario runs workspace-local with no network: `python3 tools/e2e/e2e_agentic.py --offline` → **PASS (13/13 checks)** — scoped multi-agent isolation, episode → manager/reflection → durable store, and budgeted `build_context`.

## License

MIT — see [LICENSE](LICENSE).
