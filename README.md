# Rhizoma

*the root network that remembers* — semantic retrieval for agent memory: embeddings + rerank layered over the candidate lists you already have, with a zero-dependency keyword fallback that works with no API key.

[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![Zero required deps](https://img.shields.io/badge/deps-zero-green.svg)](pyproject.toml)
[![License: MITNC-1.0](https://img.shields.io/badge/License-MITNC--1.0-red.svg)](https://github.com/the-shop/mitnc/blob/main/LICENSE)

- **Zero required dependencies** — `dependencies = []`; the keyword fallback is pure standard library.
- **Never fails hard** — no key, no network or a provider error degrades to keyword ranking and says so.
- **No vector database, no ANN index, no daemon** — a linear cosine scan over tens of thousands of memories is exact and fast enough.
- **Six tools, one contract** — retrieval, context packing and read-only memory curation, over a library, an MCP server, a Pi extension or a CLI.

## Why

Keyword search misses semantic connections: "proveedor inference" will not find "configurar modelo NaN", and when no word is shared there is no result at all. Rhizoma layers on top of keyword results, scores them semantically and re-ranks them — it enhances keyword search where it falls short, it never replaces your memory store.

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

```bash
pip install -e .              # core library — the keyword fallback needs nothing else
pip install -e ".[nan]"       # optional: the openai SDK, only for OpenAIProvider
pip install -e ".[dev]"       # optional: pytest, to run the suite
```

For the Pi / Gentle Shell hosts, `./install.sh` is the idempotent installer (extension + settings + an offline smoke test):

```bash
./install.sh               # install / clean reinstall
./install.sh --dry-run     # show what would change, touch nothing
./install.sh --uninstall   # remove the installed copies; keeps your settings
```

A fresh plugin install ships an embeddings preset pointed at a local OpenAI-compatible server (see [pi/rhizoma/README.md](pi/rhizoma/README.md)); any OpenAI-compatible endpoint works, and either capability — embeddings or rerank — can point anywhere independently.

## Quick start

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
| `rhiz search` / `rhiz context` | rank the wiki's notes through the retrieval facade (keyword path needs no API key) |
| `rhiz export-view` | emit a `rhizoma-view/1` memory-graph document (optionally `--html PATH`) |
| `rhiz backup` / `rhiz restore` | deterministic, checksum-verified memory bundles |
| `rhiz cache stats\|verify\|compact\|reset` | embedding-cache maintenance |
| `rhiz envelope merge` | merge two portable memory envelopes |
| `rhiz doctor` | read-only local-first readiness report |
| `rhiz init` | write a local-first settings file |
| `rhiz capabilities` | machine-readable capability catalogue for one workspace |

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

Opt-in, stdlib-only extensions sit on the same seams and are inert by default: semantic dedup (`src/dedup.py`), bi-temporal contradiction invalidation (`src/contradiction.py`), memory relations (`src/memory_graph.py`), per-query routing (`src/gating.py`), late-interaction MaxSim (`src/late_interaction.py`), an exact keyword index (`src/keyword_index.py`), a durable memory lifecycle (`src/memory_manager.py`, `src/memory_reflection.py`), scope enforcement (`src/memory_scope_guard.py`), portable envelopes (`src/memory_envelope.py`) and backup/restore (`src/memory_backup.py`).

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
| memory store | `NAN_ENGRAM_DB` | `~/.engram/engram.db` (always read-only) |
| local-only guard | `RHIZOMA_LOCAL_ONLY` | off; truthy values require loopback endpoints |

Embeddings and rerank resolve independently, so one can run on a local server while the other stays remote:

```bash
export RHIZOMA_EMBED_BASE_URL="http://127.0.0.1:8082/v1"
export RHIZOMA_EMBED_MODEL="Qwen3-Embedding-8B-4bit-DWQ"
export RHIZOMA_EMBED_API_KEY="<whatever key your local server expects>"
```

Tool loading and context mode (settings file `~/.pi/agent/rhizoma.json`, env override `RHIZOMA_SETTINGS`):

| Setting | Env variable | Default | Effect |
| :--- | :--- | :--- | :--- |
| `enableSmartSearch` | `RHIZOMA_ENABLE_SMART_SEARCH` | enabled | `false` removes `smart_search` |
| `enableFindRelated` | `RHIZOMA_ENABLE_FIND_RELATED` | enabled | `false` removes `find_related` |
| `rhizomaMode` | `RHIZOMA_MODE` | `read` | `read` writes nothing; `full` writes only its own wiki and provenance sidecars |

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

![Retrieval ablation](bench/results/ablation.svg)

## Tests

```bash
python -m pytest                    # full suite: tests/, tools/ and bench/; no API key needed
```

The suite runs with no `NAN_API_KEY` set — the keyword path is fully covered — and packaging is pinned by test (`tests/test_packaging.py` asserts `dependencies = []`).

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

This project is licensed under [MITNC-1.0](LICENSE), a permissive MIT-style license that excludes Anthropic, PBC and its affiliates from any rights (see [the license repository](https://github.com/the-shop/mitnc)). It is source-available, not OSI open source.