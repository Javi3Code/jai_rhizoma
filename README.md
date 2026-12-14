# JAI Context Retrieval

Recuperación de contexto para memorias y wikis — embeddings + rerank sobre las listas de candidatos que ya tienes, con un fallback sin dependencias. Funciona ya contra Engram y el proveedor es un ajuste, no un requisito. El repositorio y la distribución se renuevan a `jai-context-retrieval`; el módulo sigue siendo `smart_retrieval` y las herramientas `smart_search` / `find_related` no cambian.

[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![Zero required deps](https://img.shields.io/badge/deps-zero-green.svg)](pyproject.toml)
[![Optional NaN provider](https://img.shields.io/badge/provider-nan-orange.svg)](https://nan.builders)
[![Tests](https://img.shields.io/badge/tests-passing-brightgreen.svg)](tests/)

## Renombrado: fase 1 (nombre visible) y fase 2 (direcciones)

La fase 1 hizo que el nombre visible fuera **JAI Context Retrieval**. La fase 2 renombra las superficies que
aún llevaban el nombre viejo: la distribución pasa a `jai-context-retrieval`, la extensión a
`pi/jai-context-retrieval/`, el servidor MCP a `tools/mcp/jai_context_retrieval_mcp.py`, la skill a
`.agents/skills/jai-context-retrieval-master/` y el fichero de ajustes a
`~/.pi/agent/jai-context-retrieval.json` — con fallback al legacy `~/.pi/agent/smart-retrieval.json` cuando
el nuevo aún no existe, así que una instalación existente sigue funcionando. Lo que **no** se mueve: las
herramientas siguen llamándose `smart_search` y `find_related`, el módulo sigue siendo `smart_retrieval`
(con el módulo paralelo `jai_context_retrieval` al lado), el servidor MCP conserva su clave de registro
`smart_retrieval` y su prefijo `mcp__smart_retrieval__`, y el contrato de resultado de diez claves no cambia.

- **Una sola fuente de verdad.** Todo vive en este repositorio. Las copias instaladas de la extensión
  (`~/.gentle-shell/agent/extensions/jai-context-retrieval` y `~/.pi/agent/extensions/jai-context-retrieval`) son
  **artefactos generados**: se sincronizan con `python3 tools/settings/sync_installed_extension.py` y no se
  editan a mano, así que el host nunca corre una versión que este árbol no tenga.
- **Configuración neutra de proveedor.** Los nombres genéricos son `JAI_CTX_*`; los antiguos `NAN_*` siguen
  funcionando como alias, campo por campo, y un `JAI_CTX_*` explícito gana. Ningún endpoint, modelo o
  credencial está cableado.
- **Herramientas cargables.** `enableSmartSearch` / `enableFindRelated` (`JAI_CTX_ENABLE_SMART_SEARCH` /
  `JAI_CTX_ENABLE_FIND_RELATED`) deciden qué se publica. Ausente o `null` significa activada, así que el
  fichero de ajustes que nunca menciona estos interruptores carga exactamente las dos herramientas de siempre.
- **Modos `read` y `full`.** `JAI_CTX_MODE=read` (el valor por defecto) delega y no escribe nada: ni una caché,
  ni un sidecar, ni un directorio. `full` permite que el módulo mantenga su propio estado, y solo bajo sus dos
  rutas.
- **El comportamiento de hoy es el valor por defecto.** `read`, las dos herramientas activadas y los nombres de
  siempre: una instalación que no toca nada ve exactamente lo que veía. Una guía corta de las tres capacidades
  y del contrato congelado está en [`docs/jai-context-retrieval.md`](docs/jai-context-retrieval.md).

## At a glance

| | The number | Record |
| :--- | :--- | :--- |
| **Shipped configuration** | recall@1 **0.620** with the query instruction, **0.467** without it — no extra request, no extra latency | [§6](docs/benchmark.md#6-third-measurement-embedding-variants-and-what-the-instruction-buys) |
| **The instruction end to end** | with the reranker in the loop it is worth **+0.020** recall@1, not +0.153: the reranker absorbs it. Paraphrase recall@5 **+0.120** | [§7](docs/benchmark.md#7-fourth-measurement-the-instruction-end-to-end-and-what-the-reranker-absorbs) |
| **Embedder size** | larger **7.9 s** vs smaller **1.4 s** to embed 20 documents / 8 227 words — **5.6x** for **+0.027** recall@1 | [§6](docs/benchmark.md#6-third-measurement-embedding-variants-and-what-the-instruction-buys) |
| **Paraphrase recall@5** | keyword **0.040** → **0.840**, overall recall@1 **0.420** → **0.660** | [Benchmarks](#benchmarks) |
| **Local embedder** | p50 **469 ms** vs **919 ms**, p95 **4.2 s** vs **11.1 s**; quality a wash | [§4](docs/benchmark.md#4-first-measurement-one-run) |
| **Rerank cache** | a repeat ask over the same candidates costs **0** requests instead of 1, and the cold ask is the slow one — **7 s** median, **18.9 s** max | [§7](docs/benchmark.md#8-the-ablation-record-error-bars-cache-and-two-retractions) |
| **Cache keys** | embed cache: endpoint + model; rerank cache adds the query and one document's own content, so editing one candidate invalidates one score, not the batch — moving either knob leaves the other valid | [Settings](#settings) |
| **Embed cache writes** | one new vector costs one appended line — **820 bytes** at 200 stored vectors, **707 bytes** at 800 — instead of a whole-file rewrite of **290 KB** / **1.16 MB** | [The embedding cache file](#the-embedding-cache-file) |
| **Candidate dedup** | opt-in, no dependency: **8 → 7** candidates on a synthetic pool, the paraphrase at Jaccard **0.875** collapsed while the pair at **0.762** stayed | [Semantic candidate deduplication](#semantic-candidate-deduplication) |
| **Temporal relevance** | the 30-day decay finally receives a date: boost **1.0 → 0.0315** on the stored rows, and a 400-day-old top match drops from first to last behind a 2-day-old one | [Temporal relevance](#temporal-relevance-from-the-stores-own-timestamps) |
| **Contradiction detection** | opt-in, no dependency, no graph DB: the reference pair `trabaja con Python` / `ha migrado … a TypeScript` is a **temporal change**, not a contradiction, and an invalidated memory scores **0.0** instead of being deleted | [Contradiction detection](#contradiction-detection-by-bi-temporal-invalidation) |
| **Memory relations** | opt-in, no dependency, no graph DB: one budgeted hop adds **+1** / **+2** items to `find_related` (`2` / `6` relations read, `+0.080 ms` median in-process), the direct prefix and the four result keys unchanged | [Memory relations](#memory-relations--one-budgeted-hop-no-graph-database) |
| **Query routing** | off by default, no dependency, no model: **5/5** reference queries decide the strategy the design document freezes, and the chosen fusion moves the order on a fixed pool | [Routing per query](#routing-per-query-nan_router-off-by-default) |
| **Quality telemetry** | opt-in, zero dependencies: an event now names the plan that produced it — `strategy`, `fusion_name`, `rule_id`, `outcome` — while a call that names none writes exactly its old key set | [Optional quality fields](#optional-quality-fields-schema-version-2) |
| **Tests** | **991** in the suite; the fallback path needs no key | [Tests](#tests) |

## Why

Keyword search misses semantic connections: "proveedor inference" won't find "configurar modelo NaN", and no
word in common means no result at all. This module layers on top of keyword results, scores them semantically
and re-ranks — it never replaces Engram, it enhances it where keyword falls short.

## Features

| Method | Signature | Yields |
|---|---|---|
| `smart_search` | `smart_search(query, keyword_results=None, top_k=10)` | your candidates reordered, each with `id`, `title`, `content`, `keyword_score`, `semantic_score`, `rerank_score`, `fusion_score`, `hybrid_score`, `provider`, `tier`, plus `degraded_reason` when the semantic provider was lost |
| `find_related` | `find_related(obs_id, content=None, corpus=None, top_k=5)` | `[{"id", "title", "similarity"}, ...]` sorted by semantic closeness |

**When to use:**
- `smart_search`: Use *after* `mem_search` on a broad or ambiguous topic, or when `mem_search` returned too many plausible hits. For the first stage, pass **3-8 distinctive terms** (not a sentence) to avoid noise.
- `find_related`: with a semantic provider available, give it an `obs_id` and it resolves the observation and its candidate pool from Engram itself, so it is useful exactly when you do *not* have candidates in hand. Pass `content` or `corpus` to supply your own instead — fetching then covers only what is missing. An empty result means no semantic provider, an unknown observation, no candidates, or a failed Engram read or provider call — it is not proof that nothing related exists.

`tier` is `smart`, `soft`, `weak` or `keyword`. The first three are **relative to the query**: a z-score plus
top-1 margin computed over that result set (`src/tiering.py`), not fixed cuts — `smart` means "clear outlier
here", not "good in absolute terms", and a two-row result set collapses to `weak`. `keyword` means the
fallback ran. Scores are equally local: `hybrid_score` is not comparable across queries, and on the keyword
path it is a raw term-match count (0..8), not a similarity.

Graceful degradation to keyword-only results when NaN is unavailable — no errors, no crashes.

## How it fits together

Engram owns the memories; this module owns the ranking. Nothing is duplicated: the pieces below are separate
files with separate tests, and the plugin only decides how the capability is reached.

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

Measured effect of that ranking step, same candidate pool and same queries (75 queries, 70 memories):

```mermaid
flowchart LR
    A["paraphrase recall@5<br/>keyword 0.040"] -->|"+0.80"| B["0.840"]
    C["overall recall@1<br/>keyword 0.420"] -->|"+0.240 ± 0.097"| D["0.660"]
    E["Engram alone<br/>0.433 recall@1"] -->|"+0.067 with our pipeline"| F["0.500"]
    style A fill:#3f1d1d,stroke:#b91c1c,color:#fecaca
    style B fill:#14321f,stroke:#16a34a,color:#bbf7d0
    style C fill:#3f1d1d,stroke:#b91c1c,color:#fecaca
    style D fill:#14321f,stroke:#16a34a,color:#bbf7d0
    style E fill:#3f2f14,stroke:#d97706,color:#fde68a
    style F fill:#14321f,stroke:#16a34a,color:#bbf7d0
```

Read it as *what changes*, not as a ranking of parts: every route is shipped and selectable. Which one to use,
the 72% first-stage ceiling behind those numbers, and the error bars are in [Benchmarks](#benchmarks).

## What this improves, and what it opens

**The improvement in one line:** you can ask by meaning instead of by keyword, so the memories that share no
words with your question stop being invisible.

| You ask | Engram / keyword finds | With this module |
| :--- | :--- | :--- |
| "how do I wire up the credentials for the semantic service" | nothing — no word in common | the memory about setting `NAN_API_KEY` |
| "keep several lines of work alive without disturbing the checkout" | nothing | the memory about `git worktree` |
| "git worktree management" | already correct | still correct, with better neighbours |

On 75 queries, and without the lexical class regressing: numbers, intervals and caveats in
[Benchmarks](#benchmarks).

### The paths this opens

- **Ask the question you actually have**, in your own words and in either language, instead of guessing the
  words the note used.
- **`find_related(id)` is a capability Engram does not have.** Point it at a memory you are reading and it
  surfaces the ones you forgot you wrote.
- **Swap any part, keep the rest.** Provider (NaN / OpenAI-compatible / keyword), fusion (weighted / RRF /
  gated), rerank depth, cache location. They are separate files with separate tests, not one monolith.
- **Measure your own corpus.** `bench/` runs an ablation in one command against Engram's own engine, so "is this
  worth it for my memories" is a question with a number instead of an opinion.
- **Enable it however you work.** A Pi plugin with `enabled` and `transport` flags, a plain MCP server, or the
  library imported directly. Zero required dependencies on every route.
- **Not locked to one vendor.** NaN is the default because its embeddings and rerank are unmetered, but any
  OpenAI-compatible endpoint works.
- **A place to land later.** Engram's schema already reserves `observations.embedding`; when its own vector
  search ships, these pieces plug into that column instead of a side cache.
- **Swap the candidate source, keep the ranking.** `candidate_store.CandidateStore` is the seam: Engram, an
  in-memory pool or the caller's own corpus behind one protocol, selected by `NAN_CANDIDATE_SOURCE`, with `engram`
  still the default. No vector database joins the required set.
- **Opt into per-token scoring if you ever have token vectors.** `late_interaction.maxsim` is four lines of
  standard-library arithmetic behind an extra that installs nothing; it is never on the default path.

### What it deliberately does not do

No vector database, no ANN index, no daemon, no required dependency: at tens of thousands of memories a linear
cosine scan is exact and fast enough, and infrastructure would trade a 0.1 ms fallback for a service to operate.
It does not replace Engram either — Engram keeps the memories, this only reorders the candidates it is given.

## Install

```bash
cd jai-context-retrieval       # this repository
pip install -e .              # core module — the keyword fallback needs nothing else
pip install -e ".[nan]"       # optional: the openai SDK, only if you want OpenAIProvider
pip install -e ".[dev]"       # optional: pytest, to run the suite
pip install -e ".[late-interaction]"   # declares MaxSim; the extra is empty on purpose (no torch/faiss/colbert-ai)
```

No mandatory dependencies. The fallback path is pure standard library.

## Quick start

```python
from smart_retrieval import SmartRetrieval

retriever = SmartRetrieval()          # semantic if an embed credential is set (JAI_CTX_* or NAN_*), else keyword — no network on construction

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

These are library calls: they rank what you hand them and fetch nothing themselves — the Engram reads
described below happen on the tool path (`run_smart_search` / `run_find_related`), which resolves what the
caller leaves out. `smart_search` reorders candidates: pass them from `mem_search`, or omit `keyword_results`
— it then reads Engram's candidate pool read-only, unless that is disabled in settings. `find_related` is the
reverse: given only an `obs_id` it resolves the observation and builds its candidate pool from Engram itself,
while explicit `content` or `corpus` are used as-is and only what is missing is fetched.

At call time nothing raises. `find_related` degrades to `[]` on a failed Engram read or provider call — logged,
and marked degraded in telemetry. `smart_search` reacts differently by failure: an unavailable store returns an
error string; a failed read returns `[]` with the event marked degraded; a provider failure returns
keyword-ordered rows plus `degraded_reason` — the full result contract still holds. Configuration errors are
different and fail fast on purpose (`NAN_STRATEGY=bogus`, or the older `NAN_FUSION=bogus`, exits with a `ValueError` instead of running on
defaults). And an empty `find_related` result is not proof that nothing related exists.

To skip Engram plumbing entirely, `EngramSource` reads `~/.engram/engram.db` read-only:

```python
from sources import EngramSource
candidates = EngramSource().candidates("modelo NaN", top_k=40)   # [] if the DB is absent or unreadable
```

## Settings

| Env variable | Default | Meaning |
|---|---|---|
| `NAN_API_KEY` | unset | shared key (`sk-…`), used by whichever capability has no key of its own. Without an embed key the module runs on the keyword fallback |
| `NAN_BASE_URL` | `https://api.nan.builders/v1` | shared OpenAI-compatible base URL, used by whichever capability has no URL of its own |
| `NAN_EMBED_BASE_URL` | falls back to `NAN_BASE_URL` | embeddings endpoint — point it at any OpenAI-compatible server to move embeddings alone |
| `NAN_EMBED_API_KEY` | falls back to `NAN_API_KEY` | credential for the embeddings endpoint |
| `NAN_EMBED_MODEL` | `qwen3-embedding` | embeddings model (4096 dims, unmetered) |
| `NAN_EMBED_INSTRUCTION` | unset | the query-side task instruction: prefix every text embedded as a **query** (`Instruct: <instruction>` then `Query: <text>`, the format instruction-aware models document). Unset or blank means off; documents never carry it; the cache keys on the text actually sent, so setting it is a miss, and the plugin setting `embedInstruction` sets this variable |
| `NAN_EMBED_MAX_CHARS` | unset → off | the pre-embedding text cap, in **characters** (Unicode code points), applied per text: a prefix of each text sent to the embedder, **queries included**, never the rerank texts and never the batch total. Unset, blank, `0` or a negative value means off, so an untouched run sends exactly what it sent before. It is a measurement knob, not a default: when it bites it changes the text the endpoint saw, therefore what the vector represents, therefore the cache key — so turning it on is a cache miss and comparing two limits compares two vector spaces. The plugin setting `embedMaxChars` (an integer; `null` emits nothing) sets this variable |
| `NAN_EMBED_BASE_URL_B` | unset | **benchmark only**: second embeddings endpoint for the A/B (`--embed-base-url-b`). The provider never reads it |
| `NAN_EMBED_MODEL_B` | unset | **benchmark only**: embeddings model for that second endpoint (`--embed-model-b`) |
| `NAN_EMBED_API_KEY_B` | falls back to the embed key | **benchmark only**: credential for that second endpoint |
| `NAN_RERANK_BASE_URL` | falls back to `NAN_BASE_URL` | rerank endpoint |
| `NAN_RERANK_API_KEY` | falls back to `NAN_API_KEY` | credential for the rerank endpoint |
| `NAN_RERANK_MODEL` | `rerank` | rerank model (Qwen3-Reranker-8B, unmetered) |
| `NAN_RERANK_CACHE_PATH` | beside the embedding cache | rerank score cache: one score per document, keyed by rerank endpoint, rerank model, query text and **that document's own content**, so the same query over the same candidates costs no request and returns the same numbers, and editing or adding one candidate re-scores only the candidates this query had never seen. Unset puts it in the embedding cache's directory (`~/.engram/smart-retrieval/rerank.json` when `NAN_CACHE_PATH` is the default one), in memory when that cache is in memory; `-` or `off` disables the disk cache too. The plugin setting `rerankCachePath` sets this variable, so the cache is movable from a settings file, not only from the environment. See [the rerank cache file](#the-rerank-cache-file) for its versioned format |
| `NAN_TIMEOUT` | `30` | per-request timeout, seconds |
| `NAN_CACHE_COMPACT_ENTRIES` | unset → four times the snapshot | how many journal lines may shadow the embedding cache's snapshot before it is folded back. Unset means the threshold scales with the cache — four times the snapshot's entry count, with a floor of 256 — which is what keeps the amortised cost of one stored vector flat; a positive integer pins the count instead, so a small cache folds back at a known size. Anything else means unset. See [the embedding cache file](#the-embedding-cache-file) |
| `NAN_POOL_WIDTH` | `max(4 * top_k, 60)` | how many candidates the lexical first stage fetches for a `smart_search` that reads Engram's pool. `smart_search` over-fetches at this width and still returns `top_k`: asking for exactly `top_k` candidates left the semantic, rerank and fusion stages reordering those few memories, so no ordering improvement could beat that permutation. `top_k` reaches the retriever untouched, and a caller-supplied `keyword_results` pool is never over-fetched. Anything that is not a positive integer falls back to the default |
| `NAN_CANDIDATE_SOURCE` | `engram` | which candidate store the transport reads its pool from: `engram` (the shipped read of `~/.engram/engram.db`, or `NAN_ENGRAM_DB`), `memory` (an empty in-process store) or `caller` (a pool the caller supplies), plus any adapter registered with `register_candidate_source`. Unset, blank or an explicit `engram` leaves the tool output byte-identical; an unknown value raises `ValueError` instead of degrading into an empty result. `find_related` still resolves the observation itself from Engram, because a candidate store is not a row store. See [interchangeable candidate stores](#interchangeable-candidate-stores--a-seam-not-a-second-read) |
| `NAN_PARALLEL_SOURCES` | `1` | how many candidate sources one fan-out (`parallel.parallel_search`) may query at once. `1` is the **sequential** path: one plain loop, no thread, and exactly the results a loop returns. Above `1` the sources run in threads and the returned list stays in **declaration order**, never completion order. Unset or blank means `1`; anything that is not a positive integer is a `RuntimeWarning` naming the variable, the value and the default, and then the sequential path — a typo must never look like the parallel arm. Nothing in the MCP transport calls it yet, so a stale value cannot change a tool result. See [parallel source fan-out](#parallel-source-fan-out--order-by-declaration-not-by-finish) |
| `NAN_STRATEGY` | `weighted` | the plan's strategy: `weighted` / `rrf` / `gated` / `keyword`. An unknown value raises `ValueError` instead of running on the default, and the transport builds the fusion from the resulting plan. `NAN_FUSION` is the pre-T6 spelling of the same setting and is still honoured; `NAN_STRATEGY` wins when both are set. `weighted` stays the default; `gated` is reachable only by asking for it |
| `NAN_ROUTER` | `off` | per-query routing: `on` analyzes each query (`src/query_features.py`, stdlib only) and lets the first true rule of `R0`..`R8` decide its strategy, `off` keeps the single plan `NAN_STRATEGY` defines. An explicit `NAN_STRATEGY`/`NAN_FUSION` always wins over an inferred rule, an unknown value raises `ValueError`, and the plan used is logged as `strategy`/`fusion_name`/`rule_id` ([runtime telemetry](#optional-quality-fields-schema-version-2)). See [routing per query](#routing-per-query-nan_router-off-by-default) |
| `NAN_DEDUP_THRESHOLD` | `0.8` | Jaccard cut of the opt-in candidate dedup, in `(0, 1]`. Read **only** when a `dedup.SemanticDedup` is injected into the retriever, so with the default `dedup=None` a stale value in the environment changes nothing and cannot fail a search. A value outside the range, or one that is not a number, raises instead of falling back: this setting decides which candidates disappear from a result. Blank means unset. See [semantic candidate deduplication](#semantic-candidate-deduplication) |
| `NAN_INVALIDATIONS_PATH` | beside the embedding cache | the invalidation sidecar (`invalidations.json`) the opt-in contradiction stage reads. A single JSON file with a `version` and one entry per closed memory — never a row in `engram.db`, which stays read-only. Read **only** when a `contradiction.InvalidationStage` is constructed, so with the default `invalidations=None` a stale value changes nothing. Unset puts it in the embedding cache's directory (`~/.engram/smart-retrieval/invalidations.json` when `NAN_CACHE_PATH` is the default one) and leaves it unread when that cache is in memory; `-` or `off` disables it. A missing, corrupt or wrong-shaped file is an empty sidecar, never a failed search. See [contradiction detection](#contradiction-detection-by-bi-temporal-invalidation) |
| `NAN_MEMORY_GRAPH_PATH` | beside the embedding cache | the relationship sidecar (`memory_graph.sqlite3`, one `relations` table) the opt-in expansion hop reads. Opened **read-only and never created**, so the file's absence is the shipped behaviour: `find_related` returns its direct neighbourhood exactly as before and no search writes state. Unset looks for it in the embedding cache's directory (`~/.engram/smart-retrieval/memory_graph.sqlite3` when `NAN_CACHE_PATH` is the default one) and finds nothing when that cache is in memory; `-` or `off` disables it whatever else is set; an explicit path reads that file. See [memory relations](#memory-relations--one-budgeted-hop-no-graph-database) |
| `NAN_EXPLAIN` | unset → off | **opt-in** score explanation: with the literal `1`, every *ranked* `smart_search` result carries one extra `score_parts` object with the components that produced its `hybrid_score` — `keyword`, `semantic`, `rerank`, `fusion`, `memory_boost`, `invalidation`, `hybrid` — and nothing else about the result changes. Unset, blank or **any** other value (`0`, `true`, a typo) means off: no key is added and nothing is raised, because this reports on a run that already happened. The frozen ten-key contract is the default and the only shape a caller can rely on. See [optional score explanation](#optional-score-explanation-nan_explain-off-by-default) |
| `NAN_TELEMETRY_PATH` | unset | **opt-in** runtime telemetry: set a JSONL path and every tool call appends one event (see below) |
| `NAN_TELEMETRY_MAX_BYTES` | `1048576` | rotate the live telemetry log to a dated sibling past this size |
| `NAN_MAX_RETRIES` | `2` | bounded retries on 429 / 5xx, honouring `Retry-After` |
| `NAN_MAX_RETRY_WAIT` | `5` | cap, seconds, on a single retry wait |
| `OPENAI_API_KEY` | unset | any OpenAI-compatible provider |
| `OPENAI_BASE_URL` | `https://api.openai.com/v1` | OpenAIProvider base URL |
| `OPENAI_EMBED_MODEL` | `text-embedding-3-small` | OpenAIProvider embeddings model |
| `OPENAI_TIMEOUT` | `30` | OpenAIProvider per-request timeout |

> NaN's embeddings and rerank consume **zero credits** (unmetered) — the semantic layer is free to run.

### Herramientas cargables: `enableSmartSearch` y `enableFindRelated`

Un solo repositorio, dos herramientas, y **cada una se carga o no se carga**. Los nombres no cambian
(`smart_search` y `find_related`), sus descripciones tampoco, y el sobre de resultado es el mismo: lo
único que cambia es qué herramientas se publican.

Las dos están **activadas por defecto**. Una instalación que nunca menciona estos ajustes carga
exactamente las dos herramientas que cargaba antes; por eso un valor ausente o `null` no emite ninguna
línea y no hay forma de perder una herramienta por omisión.

| Ajuste (JSON) | Variable de entorno | Por defecto | Qué hace |
|---|---|---|---|
| `enableSmartSearch` | `JAI_CTX_ENABLE_SMART_SEARCH` | activada (`null` o ausente) | `false` retira `smart_search` |
| `enableFindRelated` | `JAI_CTX_ENABLE_FIND_RELATED` | activada (`null` o ausente) | `false` retira `find_related` |

```json
{
  "enableSmartSearch": true,
  "enableFindRelated": false
}
```

Con ese archivo se carga solo `smart_search`:

- **Transporte `native`**: la extensión registra únicamente las herramientas activadas, así que
  `find_related` ni siquiera aparece como herramienta de Pi.
- **Transporte `mcp`**: el registro del servidor MCP no cambia (mismo nombre `smart_retrieval`, mismo
  prefijo `mcp__smart_retrieval__`), pero `tools/list` devuelve solo las herramientas activadas. Una
  llamada a una herramienta desactivada se rechaza con un error que nombra el interruptor, nunca se
  ejecuta en silencio:

```text
Tool 'find_related' is disabled. Set JAI_CTX_ENABLE_FIND_RELATED=true in the environment, or
"enableFindRelated": true in the plugin settings file, to load it.
```

Valores aceptados: `true`/`false`, `1`/`0`, `on`/`off`, `yes`/`no` (sin distinguir mayúsculas ni
espacios). Un valor distinto de esos se trata como una errata, no como una decisión: la herramienta
**sigue cargada** y se escribe un aviso en stderr nombrando la variable, el valor y el valor por defecto,
para que un dedazo no pueda esconder una herramienta que el usuario no quería quitar.

Los dos interruptores no son credenciales y no llevan credencial: se pueden escribir en el fichero de
ajustes sin problema, y un valor que no sea booleano se rechaza al cargar (`must be a boolean`).

### Modo de recuperación de contexto: `JAI_CTX_MODE`

`src/jai_context_retrieval.py` es un **módulo paralelo**: envuelve `SmartRetrieval` y delega las dos
herramientas con el mismo contrato de resultado (diez claves en una búsqueda, cuatro en `find_related`). No
añade, renombra ni quita ninguna clave, y el nombre del módulo y el de `smart_retrieval` conviven en el
mismo repositorio (`pyproject.toml`, `py-modules`).

| Variable | Ajuste (JSON) | Por defecto | Qué hace |
|---|---|---|---|
| `JAI_CTX_MODE` | `jaiContextMode` | `read` | `read` delega y no escribe nada; `full` puede escribir sus sidecars |
| `JAI_CTX_WIKI_PATH` | `jaiWikiPath` | `~/.engram/smart-retrieval/jai-context/wiki.json` | las filas de notas que `full` escribe |
| `JAI_CTX_SIDECAR_PATH` | `jaiSidecarPath` | `~/.engram/smart-retrieval/jai-context/provenance.json` | el registro de procedencia que `full` escribe |

Las dos rutas tienen clave de ajustes (`jaiWikiPath`, `jaiSidecarPath`) desde T4, **añadidas las últimas**
y silenciosas cuando faltan o valen `null`: un fichero que no las menciona imprime exactamente las mismas
líneas que antes. Dos ficheros más se derivan de esas rutas y no se configuran aparte: `links.json` junto a
las notas e `invalidations.json` junto al registro de procedencia (o donde ya apunte
`NAN_INVALIDATIONS_PATH`, que es el mismo lector).

**`read` es el valor por defecto y el comportamiento de hoy**: la fachada delega y no hace nada más — ni
una escritura, ni una caché, ni un sidecar, ni un directorio. Engram sigue siendo de solo lectura, así que
una instalación que ya corre junto a gentle Engram ve exactamente lo que veía antes.

**`full`** deja que el módulo tenga su propio estado, y **solo** bajo esas dos rutas. La procedencia es un
canal lateral (`provenance(query_o_id)`): nunca viaja como clave del resultado, porque el contrato del
resultado está congelado. `ingest_note(title, content)` es idempotente por título y hash SHA-256 del
contenido: reingestionar la misma nota añade **0 filas** y no escribe ni un byte. En `full` no se escribe
nunca `engram.db`: el módulo no importa ni `sqlite3`.

```python
from jai_context_retrieval import ContextRetrieval

retriever = ContextRetrieval(mode="full")
retriever.ingest_note("Modo review", "el gate corre una vez por unidad")
retriever.ingest_note("Modo review", "el gate corre una vez por unidad")  # added: 0
retriever.wiki_index()["count"]                                            # 1
retriever.provenance(1)["content_hash"]                                    # sha256 del contenido
```

Un valor de modo distinto de `read` y `full` **lanza** `ValueError` en vez de caer al valor por defecto, y
el fichero de ajustes lo rechaza al cargar (`invalid value 'write'`): una errata no puede hacer que `full`
parezca ejecutado. En `read`, `ingest_note()` lanza `PermissionError` y no crea nada.

No se reclama ninguna mejora de calidad: es el mismo recuperador detrás de un interruptor de modo, y el
objetivo es que `read` no pueda haber cambiado.

### Enlaces, procedencia e invalidación explícita (T4)

Tres funciones de memoria/wiki, **todas de canal lateral**: ninguna añade una clave al resultado de
`search` ni de `related`, y ninguna llama a un modelo.

**`context_links(nota_o_consulta)`** devuelve los *backlinks* y las *menciones sin enlace* de una nota (por
id o por título) o de una consulta:

- un backlink es una nota cuyo enlace explícito `[[destino]]` resuelve al sujeto, por id o por título y sin
distinguir mayúsculas; un destino que no resuelve **no** es un backlink;
- una mención sin enlace es una nota que usa **todos** los términos de 3 o más caracteres del título del
sujeto (o de la consulta) y no lo enlaza en ningún sitio. Dos caracteres no son un término, y las palabras
función de la lista cerrada `LINK_STOPWORDS` tampoco;
- el orden es por id de nota, así que el resultado no depende del orden del fichero.

Se calcula **en memoria** en `read` —sin escribir nada, ni el sidecar ni el directorio— y en `full` se
guarda en `links.json` junto a las notas, con una fila por sujeto y el hash del contenido derivado: la misma
respuesta añade **0 filas** y no escribe ni un byte.

**`provenance(query_o_id)`** amplía su diccionario con `source_path`, `created_at` y `updated_at` leídos de
la fila de la wiki (`content_hash` ya estaba). Una fila escrita antes de esos campos se lee con
`source_path` vacío y `updated_at` igual a su `created_at`, nunca en blanco.

**`record_invalidations()`** es el **productor** del sidecar que `contradiction.InvalidationStage` ya lee
(el hueco conocido: «el lector existe, el productor no»). Solo obedece una sintaxis explícita —una línea
propia `supersedes: <id>` en el contenido de la nota— y escribe a través de `save_invalidations`:

```text
la nota nueva dice:
    supersedes: 3

→ entrada {id: 3, kind: temporal_change, relation: supersedes, superseded_by: <nota nueva>,
           valid_at: created_at de la 3, invalid_at: created_at de la nueva}
```

Lo que **no** hace, por diseño: no llama a `decide()`, no busca contradicciones en prosa y no adivina. La
prosa que menciona la palabra no registra nada; un marcador que nombra una nota inexistente se informa en
`unresolved` y no escribe; una nota que se nombra a sí misma se rechaza. Desconocido sigue siendo
desconocido. Es idempotente (misma terna `(id, superseded_by, kind)` → 0 filas, 0 bytes) y nunca reemplaza
las entradas que escribió otro productor: el sidecar es una auditoría y se corrige añadiendo.

```python
retriever = ContextRetrieval(mode="full")
retriever.ingest_note("Endpoint", "el endpoint es http://127.0.0.1:8000/v1")
retriever.ingest_note("Endpoint nuevo", "el endpoint es http://127.0.0.1:9000/v1\nsupersedes: 1")
retriever.context_links(1)["backlinks"]        # [] (nadie lo enlaza todavía)
retriever.record_invalidations()["added"]      # 1
retriever.record_invalidations()["added"]      # 0, y ni un byte escrito
```

En `read`, `record_invalidations()` lanza `PermissionError` y `context_links()` deriva sin tocar el disco.

### Provider-neutral names and strict mode (`JAI_CTX_*`)

The layer is not tied to one vendor. Embeddings and rerank are two capabilities that each resolve
their own endpoint, credential and model, so either half may be served by **any** OpenAI-compatible
endpoint and **any** model id that endpoint serves: nothing in `src/` knows which models exist. The
generic names are `JAI_CTX_*` (`src/provider_config.py`, stdlib only) and the legacy `NAN_*` names keep
working, field by field. First match wins:

**explicit constructor argument → `JAI_CTX_*` → legacy `NAN_*` → default**

| Setting | Generic | Legacy chain | Default |
|---|---|---|---|
| embed endpoint | `JAI_CTX_EMBED_BASE_URL` | `NAN_EMBED_BASE_URL` → `NAN_BASE_URL` | `https://api.nan.builders/v1` |
| embed credential | `JAI_CTX_EMBED_API_KEY` | `NAN_EMBED_API_KEY` → `NAN_API_KEY` | unset → keyword fallback |
| embed model | `JAI_CTX_EMBED_MODEL` | `NAN_EMBED_MODEL` | `qwen3-embedding` |
| rerank endpoint | `JAI_CTX_RERANK_BASE_URL` | `NAN_RERANK_BASE_URL` → `NAN_BASE_URL` | `https://api.nan.builders/v1` |
| rerank credential | `JAI_CTX_RERANK_API_KEY` | `NAN_RERANK_API_KEY` → `NAN_API_KEY` | unset |
| rerank model | `JAI_CTX_RERANK_MODEL` | `NAN_RERANK_MODEL` | `rerank` |
| timeout (s) | `JAI_CTX_TIMEOUT` | `NAN_TIMEOUT` | `30` |
| retries | `JAI_CTX_MAX_RETRIES` | `NAN_MAX_RETRIES` | `2` |
| retry wait cap (s) | `JAI_CTX_MAX_RETRY_WAIT` | `NAN_MAX_RETRY_WAIT` | `5` |
| provider | `JAI_CTX_PROVIDER` | `NAN_PROVIDER` | `auto` |
| strict | `JAI_CTX_STRICT` | `NAN_STRICT` | off |

An empty or blank variable means "not set" and falls through to the next link, never "set to
nothing". A non-numeric policy value raises a `ValueError` that names the variable to fix. An unknown
provider name raises too, instead of silently meaning `auto`. The plugin settings surface carries the
same family as `jaiProvider`, `jaiEmbedBaseUrl`, `jaiEmbedModel`, `jaiRerankBaseUrl`, `jaiRerankModel`,
`jaiTimeoutSeconds`, `jaiMaxRetries`, `jaiMaxRetryWaitSeconds` and `jaiStrict`, appended at the end of
the mapping so a legacy settings file still emits byte-identical output.

`ProviderConfig` is the resolved object, and every rendering of it (`repr`, `str`, `redacted()`) masks
both credentials with `***`: it is safe to log, and "unset" stays distinguishable from "set". Neither
`fingerprint()` nor `rerank_fingerprint()` contains a credential — they carry the provider name, the
model and the endpoint, and nothing else, which is why moving a key never invalidates a cache and
moving an endpoint always does. `PROVIDER_REGISTRY` / `register_provider(name, factory)` is where the
provider names live; `nan`, `keyword` and `openai` are registered as they were, and a registered name
reaches telemetry unchanged through each result's `provider` field.

**Strict mode** (`JAI_CTX_STRICT=1`, legacy `NAN_STRICT=1`) turns a lost semantic provider into an
error instead of a degradation: `SmartRetrieval()` raises instead of selecting `KeywordProvider`, and a
failure mid-search re-raises instead of returning the keyword-ordered pool. Off — the default, and what
every interactive/MCP caller gets — behaviour is unchanged: keyword order, `tier: keyword` and
`degraded_reason="no_semantic_provider"`. Only the literal `1` enables it; `true`, `yes`, `0` and a typo
are off, because this guard must never break the interactive path it exists to protect. `find_related`
keeps its own contract under strict mode: an empty list with a recorded reason is an answer, not a
ranking.

### Embeddings locally, rerank on NaN

Each capability resolves its own endpoint, credential and model, first match wins, so embeddings can run
on a local OpenAI-compatible server while rerank stays remote — no code change, and no default moves:

```bash
# Embeddings: the local server (any OpenAI-compatible /v1)
export NAN_EMBED_BASE_URL="http://localhost:<port>/v1"
export NAN_EMBED_MODEL="qwen3-embedding"
export NAN_EMBED_API_KEY="<whatever key your local server expects>"

# Rerank: stays on NaN
export NAN_RERANK_BASE_URL="https://api.nan.builders/v1"
export NAN_RERANK_MODEL="rerank"
export NAN_RERANK_API_KEY="$(security find-generic-password -s NAN_KEY -w)"
```

`NAN_TIMEOUT`, `NAN_MAX_RETRIES` and `NAN_MAX_RETRY_WAIT` stay shared by both. The embedding cache follows
the endpoint that actually produces the vectors: changing `NAN_EMBED_BASE_URL` or `NAN_EMBED_MODEL` starts
a fresh set of entries, while changing the rerank endpoint leaves every stored vector valid. The rerank score
cache follows the rerank endpoint the other way round: it is keyed on the rerank endpoint, the rerank model,
the query text and each document's own content, so moving the **rerank** endpoint starts a fresh set of scores
(the first ask is paid again, and the answer cannot differ) while moving the embed endpoint leaves them
valid. Editing one candidate invalidates one score and leaves the rest of the batch warm: the documents this
query has no score for are the only ones sent to the endpoint, and the answer still holds one entry per
document, in the caller's positions. The embed credential is what makes the provider usable at all: a
configuration with only a rerank key cannot embed, so it runs the keyword fallback instead of failing on
every call.

#### The embedding cache file

A small cache is one flat JSON object, `{<key>: <vector>, …}`, written atomically (temporary file in
the same directory, then a rename): one cheap write, and the shape anything else reading this file
already expects. Past **64 stored vectors** the store stops re-serialising the whole dictionary and
appends **one JSONL line per new vector** to a journal beside it, `embeddings.json.journal`:
`{"k": <key>, "v": <vector>}`. The cost of storing a vector therefore stops depending on how many
vectors are already stored: one 128-dimension vector costs **820 bytes** written against 200
stored vectors and **707 bytes** against 800, where the whole-file rewrite cost **290 KB** and
**1.16 MB** in the same run. Growing a cache to 800 vectors wrote **1 502 192** bytes instead of
**48 947 221** — the same cache, the same answers. A cache file written by an earlier version is
read unchanged: it already is the flat snapshot this code reads first, and it starts appending to a
journal beside itself once it passes the threshold.

On load the snapshot is read first and the journal is replayed over it **in order, last entry for
a key wins**, so a journal that survives beside a snapshot already containing its entries replays
to identical values. A line a killed process left half-written is not JSON and is skipped; a line
that is not a usable record is skipped too. A journal that cannot be read at all is no journal —
the cache is then exactly the snapshot, which is merely colder. The journal alone is a complete
cache: a snapshot that is missing or unreadable still leaves every appended vector available.

**Compaction** folds the journal back into the snapshot. It triggers when the journal holds more
lines than the threshold — four times the snapshot's entry count, with a floor of 256, or the
exact number in `NAN_CACHE_COMPACT_ENTRIES`. The order is the safety argument: the snapshot is
replaced atomically **while the journal is still whole**, and only then is the journal discarded.
A crash before the rename leaves the previous snapshot valid and every appended entry still in
the journal; a crash between the rename and the discard leaves a snapshot that already holds those
entries plus a journal that replays them to the same values, because the last entry wins. The
reverse order is the only unrecoverable one, and it is the one the code does not do.

Two costs, both deliberate: while both files exist the cache occupies up to five times the
snapshot's bytes (the snapshot plus four times its entries in the journal) before the journal is
folded away, and a cache below the 64-entry threshold pays one whole-file rewrite per miss, as it
always did. Nothing in the cache can fail a search: an unreadable or wrongly shaped snapshot is an
empty cache, an unwritable journal leaves the vectors served from memory, and `-`/`off` (or
`cache_path=None`) still means no file at all. The **rerank** cache keeps its own single versioned
file and writes no journal (see below).

#### The rerank cache file

The file is `{"version": 2, "entries": {<query index>: {"scores": {<document hash>: <score>},
"order": [<document hash>, …]}}}`: the query index is the rerank fingerprint plus the query text, and each
entry holds one number per document content hash. It is written atomically (temporary file plus rename), a
corrupt or wrongly shaped file is an empty cache, and nothing in the cache can fail a search.

**A cache file from before this shape is read as an empty cache, not migrated.** The previous key hashed the
whole document list and the file stored no per-document identity at all, so there is nothing to split into
per-document scores; the first search after upgrading pays one rerank and the file is rewritten in the
current shape. A version marker is in the file so a future shape change invalidates a file instead of
misreading it.

**Known cost:** scores for documents a query no longer asks about are kept, because a document edited away
and back is a hit again. The file therefore grows with the number of distinct contents a query has been
asked over, not just with the current pool; pruning is not implemented and `-`/`off` remains the way to
keep no file at all.

### The same move from the plugin settings file

When the capability is reached through the plugin, the split is installed in its settings file instead of
a shell profile. `embedBaseUrl`, `embedModel`, `rerankBaseUrl` and `rerankModel` (camelCase, `null` =
fall back to the shared endpoint and the module default) are converted by `tools/settings/settings_bridge.py`, one
variable each: the embed pair becomes the two `NAN_EMBED_*` endpoint variables and the rerank pair the two
`NAN_RERANK_*` ones, which is what makes the two capabilities move independently. Those four are no longer
the whole file: the keys that act on those same two paths (`rerankCachePath`, `embedInstruction`,
`embedMaxChars`) are converted beside them, each to its own variable, and `tools/README.md` lists the
mapping. The bridge is the single schema and the single conversion, so both routes cannot drift apart. An
invalid endpoint — not `http(s)`, no host, or carrying user info as a credential — is refused at load time
with a `Validation Error` naming the setting, and so is a wrong type: a JSON `true`/`false` is not an
integer for `rerankDepth` or `topK`, and a value that spans lines is refused because the bridge prints one
`KEY=value` line per variable. No credential belongs in the file at all: a credential-shaped key is
rejected, keys come from the environment.

### Loading the key from the OS keychain

```bash
export NAN_API_KEY="$(security find-generic-password -s NAN_KEY -w)"
```

The module only ever reads these variables from the environment; it never touches the keychain itself and
never reads a credential from a settings file. A timeout is always set, because a hang is not graceful
degradation.

## Graceful degradation

| Situation | `smart_search` | `find_related` |
|---|---|---|
| NaN available | candidates reordered by fusion, tiers from the score distribution | related memories with similarity; given only an `obs_id`, it resolves the observation and its pool from Engram itself |
| NaN unavailable | keyword order, `tier="keyword"`, `degraded_reason="no_semantic_provider"`, no network | `[]` — semantic-only, so the task is deferred, nothing is fetched, no error |
| provider errors / 429 after retries | keyword order plus `degraded_reason`; the full result contract still holds | `[]` plus `degraded_reason="provider_error"` and one logged line |
| no candidates / no content | `[]` | it fetches what is missing when given an `obs_id`; `[]` if the observation is unknown or the pool comes back empty — an empty result, never an error |
| Engram store unavailable or unreadable | an error string, returned by the tool | `[]` plus `degraded_reason="engram_unavailable"` and one logged line |
| Engram read fails (schema drift, corrupted store) | `[]` plus `degraded_reason="engram_read_failed"` and one logged line | `[]` plus `degraded_reason="engram_read_failed"` and one logged line |

Getting keyword results because no semantic provider could be reached is a **degradation and says so**.
Asking for them on purpose (`JAI_CTX_PROVIDER=keyword` / `NAN_PROVIDER=keyword`) is a choice and is not
marked degraded. An empty `find_related` result, for any of the reasons above, is not proof that nothing
related exists.

This table is the interactive contract and it does not depend on the provider: `nan` in the first column
means "an embed credential is configured for whatever endpoint you named". A measurement run can turn the
first two rows into errors with `JAI_CTX_STRICT=1` (legacy `NAN_STRICT=1`), so an arm that never ranked
cannot be recorded as a result — see
[provider-neutral names and strict mode](#provider-neutral-names-and-strict-mode-jai_ctx_).

`.stats()` reports `total_calls`, `degraded_count` and `degradation_rate`, so silence is measurable.

## Runtime telemetry

Telemetry answers, from live use, the three production questions: *does it
work?* (errors, fallbacks), *does it work well?* (empty-rate, score drift),
*at what cost?* (latency). It is **opt-in and off by default**: nothing is
written until you set `telemetryPath` in the settings file (or
`NAN_TELEMETRY_PATH` in the environment). One JSON event per tool call:

```json
{"ts":"2026-11-30T20:24:05Z","tool":"smart_search","query":"engram benchmark",
 "source":"engram_db","n_candidates":12,"n_results":5,"top_score":0.83,
 "tiers":{"strong":2,"weak":3},"provider":"nan","degraded":false,
 "degraded_reason":null,"latency_ms":412.0}
```

Contract: never raises (a telemetry failure can never break retrieval),
self-rotates at 1 MiB so the live log stays bounded, stores the query text
truncated to 200 characters (enough to mine misses, small enough to stay
compact). Both transports — native bridge and MCP server — run through one
shared execution path, so events cannot drift between them.

### Optional quality fields (schema version 2)

An event may also carry the decision that produced it, which is what lets a
difference in recall or latency be attributed to a strategy without reading the
code. These fields are **optional and versioned**: a call that supplies none
writes exactly the key set shown above, an old event stays readable, and a
reader that ignores the new keys keeps working unchanged.

| Field | Accepted values | Where it comes from |
| --- | --- | --- |
| `schema_version` | `2` | stamped only when another field in this table is written |
| `strategy` | `KeywordOnly`, `HybridWeighted`, `RRF`, `TemporalRerank`, `GraphExpansion`, `CandidateExpansion`, `Gated` | the plan the retriever was built from |
| `fusion_name` | one printable line, ≤ 80 chars | the fusion object's own `name()` |
| `rule_id` | `R0`..`R8`, `explicit` | the rule table (`src/gating.py`); `explicit` when the environment named the strategy |
| `outcome` | `ok`, `empty`, `degraded` | measured on that call |
| `rerank_calls`, `cache_hits`, `tokens_in`, `tokens_out` | non-negative integers | only when the provider reports them — never estimated |

The names above are the closed vocabulary (`EXTRA_FIELDS` in
`src/telemetry.py`): a name outside it is never written, so no caller can push
free text, a raw query or a credential into the log through this channel. A
value outside its vocabulary drops that one field and leaves the rest of the
event intact — telemetry is best-effort and never raises. A measured base field
always wins over an extra of the same name (`n_candidates`), and query
truncation is untouched: the query channel is not part of the vocabulary.

Only `smart_search` supplies them today, because it is the one tool with a
plan: a `find_related` event keeps exactly its previous key set. And a counter
appears only when something measured it — no provider on this build reports
usage, so `tokens_in` / `tokens_out` stay absent instead of being estimated
from the query length.

A routed event therefore carries, next to the legacy fields:

```json
{"schema_version":2,"strategy":"RRF","fusion_name":"RRF(k=60)","rule_id":"R3","outcome":"ok"}
```

### Test vs real calls

Every event carries a `test` boolean. The source of truth is the environment
variable `NAN_TELEMETRY_MODE` (read at call time, so it is a per-process
property, not an import-time constant):

- `NAN_TELEMETRY_MODE=test` (case-insensitive) → `"test": true` — harness,
  bench, and manual trial calls.
- unset or any other value → `"test": false` — a real call.

`tools/mcp/test_mcp.py` sets `test` mode itself, so runs through the test harness
never pollute the real log. Old events written before this field existed are
treated as real (the change is additive; older readers ignore the field).

Inspect and maintain it with the repo tool — local material: `tools/telemetry/` is git-ignored and
never versioned, so it exists on this machine only. `report` and `queries` describe
**real events only** by default, so the production picture is never diluted
by harness runs:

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

`report` ends with one line per tool — calls, empty rate, degraded rate and
p95 latency — so a healthy `smart_search` cannot mask a `find_related` that
returns nothing. `telemetry.report_stats` (the shape any JSON consumer reads)
also groups the same selection by `strategy` in `by_strategy`: calls, empty and
degraded counts, average latency and average top score per strategy, with
events written before the field existed landing in an `unknown` bucket, so the
buckets still add up to `total_calls`. That bucket also collects a tool that
names no strategy at all (`find_related`), which is the honest reading: the log
cannot attribute a call it never labelled. The CLI's `report` prints the per-tool
lines; it does not print the strategy breakdown yet. `compact` archives carry
the per-group `strategies` list. `queries` lists the groups of
**every** tool, not just
`smart_search`: the columns are `tool`, `calls`, `empty`, `degr`, `avg_ms`,
and the group text (the query for `smart_search`, `obs:<id>` for
`find_related`).

`prune` rewrites the live log in place, dropping events matched by any of the
given filters (OR semantics): `--test`, `--query SUBSTR` (case-insensitive
substring on the query), `--obs-id ID`, `--before YYYY-MM-DD` (strictly
before). Without `--yes` it only previews how many events each filter would
drop and the resulting file size, like `purge`. Lines that are not valid
JSON — a truncated tail, garbage — are preserved verbatim and never dropped.
Use it to clear accumulated test calls while keeping the real ones that tell
you whether jai-context-retrieval works well with Engram.

`compact` archives the live log into `events.compact.<date>.jsonl` (one line
per (tool, query) group with call counts, empty counts, degradation and
latency), truncates the live log, and deletes archives older than
`--keep-days` (default 30). Nothing accumulates: the live log is bounded by
rotation, history is bounded by compaction, `prune` clears selected events
(test calls, one bad day, one query), and `purge --yes` removes every trace
when you want it gone.

### Reviewing it

`telemetry-review` is an agent skill (LLM-first) encoding the
evidence-driven loop: read `report`/`queries`, classify misses (corpus gap vs
candidate generation vs ranking), then accept, maintain, or propose a change
validated against the bench. Ask any session in this repo to "revisar telemetría"
or "telemetry review" to run it. The skill is committed in the repository at
`.agents/skills/telemetry-review/`, the single home of every skill here
(`.agents/skills/jai-context-retrieval-master/` lives beside it); there is no install
step — the agent loads the committed copy directly, so a worktree can never
drift from the skill it runs.

## Benchmarks

Measured, not claimed, and every number here links to the record that carries its method, error bars and caveats:
[the benchmark record](docs/benchmark.md). `bench/` is the in-repo lab — 70 Engram-style memories and **75
queries** (25 lexical / 25 paraphrase / 25 conceptual), with every arm ranking **the same candidate pool** from the
same inputs, so the setup cannot decide the outcome. Regenerate everything with one command:

```bash
export NAN_API_KEY="$(security find-generic-password -s NAN_KEY -w)"   # optional
python3 bench/run_benchmark.py        # full run: publishes the evidence below
python3 bench/make_charts.py          # rebuilds the SVGs from bench/results/summary.json
python3 bench/audit_queries.py        # proves paraphrases share no content word
```

**Two embedding endpoints in one run.** Two manual runs diffed by hand cannot promise the same queries, the same
candidate pool or the same reranker, so a second endpoint measures both semantic arms in one session with
mean/p50/p95 latency ([how](bench/README.md#two-embedding-endpoints-in-one-run)):

```bash
export NAN_API_KEY="$(security find-generic-password -s NAN_KEY -w)"   # rerank stays here
python3 bench/run_benchmark.py --embed-base-url-b http://localhost:<port>/v1 --embed-model-b <model>
```

Those flags fall back to the benchmark-only variables in [Settings](#settings). They are read by the benchmark,
never by the provider, and without one declared the run is byte-for-byte the run above.

![Retrieval ablation](bench/results/ablation.svg)

### What each piece is for

No piece here replaces another. Engram is a good first stage, the lexical fallback is instant and never fails, and
embeddings add the meaning that neither has. This table exists to answer one operational question — **which
combination should the agent use for the query in front of it?** — not to crown one.

Same 75 queries, same candidate pool, so the only difference is the route:

| Route | recall@1 | recall@5 | recall@10 | MRR@10 | nDCG@5 | Reach for it when |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| `keyword` — stdlib fallback | 0.420 | 0.560 | 0.620 | 0.575 | 0.530 | latency matters more than recall, or no key is available |
| `engram` — Engram's own FTS5 | 0.433 | 0.587 | 0.640 | 0.603 | 0.555 | you want Engram's ranking untouched |
| `engram+vectors` — Engram recall, embeddings re-rank | 0.453 | 0.607 | 0.653 | 0.626 | 0.578 | a cheap boost without paying for rerank |
| `engram+pipeline` — Engram recall, full pipeline | 0.500 | 0.633 | 0.660 | 0.669 | 0.614 | you must keep Engram as the first stage |
| `semantic` — embeddings rank the whole corpus | 0.660 | 0.840 | 0.920 | 0.852 | 0.798 | recall matters and the corpus fits in memory |

Paired bootstrap of the semantic route against the lexical fallback, 10,000 resamples, 95% CI — every interval
excludes zero, so the gain is not a sampling accident: **recall@1 +0.240 ± 0.097**, recall@5 +0.281 ± 0.107,
nDCG@5 +0.269 ± 0.095.

**The one number that decides the route.** Engram's first stage puts at least one relevant memory in its top 40
for **72%** of queries (recall@40 0.667). Any reranker stacked on top inherits that ceiling — not because it
ranks badly, but because it cannot promote what was never returned. So the practical rule is:

- corpus fits in memory, and recall is the goal → let embeddings rank everything;
- corpus is large, or Engram is the system of record → let Engram recall, and let the pipeline order what it
  returns, knowing 28% of targets are out of reach before ranking starts.

Neither rule is a win for a component. Both routes are shipped, and which one runs is a setting.

### Where it helps, and where it does not

**recall@5 by query class** (the same runs as above):

| Class | keyword | Engram | Engram + pipeline | ours (full corpus) |
| :--- | ---: | ---: | ---: | ---: |
| lexical | 0.980 | 0.980 | 0.980 | **1.000** |
| **paraphrase** | 0.040 | 0.120 | 0.200 | **0.840** |
| conceptual | 0.660 | 0.660 | **0.720** | 0.680 |

Queries that share no content word with their target go from **4% to 84% recall@5**. Lexical is untouched.
Conceptual is a wash, and we say so: across five runs it has landed anywhere from 0.44 to 0.72, so no stable
claim is made in either direction.

### Which fusion, and when

Every strategy is selectable (`--fusion`, or the `fusion` setting) so the choice can be made per deployment
rather than argued:

| Fusion | recall@1 | recall@5 | recall@10 | Shape of the job |
| :--- | ---: | ---: | ---: | :--- |
| weighted (default) | 0.600 | 0.787 | 0.860 | you trust both scores and want the top of the list right |
| rrf (k=60) | 0.473 | 0.647 | **0.887** | you read a wide window and only need the target somewhere near the top |
| gated | 0.460 | 0.607 | 0.707 | kept because it was measured; it did not pay off here |
| keyword only (`--fusion keyword`) | 0.420 | 0.560 | 0.620 | no semantic provider at all |

Rank fusion (`rrf`) is the mainstream default in the literature; here it gives up the headline metrics and
takes recall@10 instead. That is not a verdict against it: it ignores score magnitudes, and at this corpus size the
magnitudes carry signal. On a corpus where the scores are poorly calibrated, the rank-based route is the
sensible one — which is exactly why it stayed in the box.

#### The plan behind the strategy (`decide_plan`, `R0`..`R8`)

`src/gating.py` has two layers. `should_use_semantics` is the pure gate it always was: keyword scores in,
"is the lexical signal conclusive?" out, no state and no environment. On top of it sits the explicit plan, so a
strategy is a decision with a name instead of a wrapper one fusion happened to be:

```python
import gating

plan = gating.decide_plan({"has_identifier": True, "paraphrase_score": 0.0}, top_k=10)
plan.rule_id          # 'R1'    — the first true rule of ROUTER_RULES
plan.strategy         # 'KeywordOnly'
plan.fusion_strategy  # 'keyword' — the name the transport turns into a fusion
plan.fusion_name      # 'Keyword-Only' — what that fusion prints
plan.top_k, plan.rerank_depth, plan.allow_candidate_expansion, plan.fallback_reason
```

`decide_plan(features, top_k, rerank_depth=20)` walks `ROUTER_RULES` in order and the **first true rule wins**;
a later rule never reopens a decision. Features are the query analyser's signals (`has_provider`,
`has_identifier`, `paraphrase_score`, `temporal_cues`, `has_timestamp`, `relational_cues`, `has_graph`,
`breadth_cues`, `ambiguity`), read from a mapping or from an object's attributes; anything absent takes the
conservative default, so an empty mapping is a decision too (`R8`). The table, its thresholds and its rules:

| # | Decides when | Strategy | Threshold |
| :--- | :--- | :--- | :--- |
| R0 | no semantic provider | `KeywordOnly` | `has_provider` false |
| R1 | identifier, no definition particle | `KeywordOnly` | `paraphrase_score < 0.3` |
| R2 | temporal cue with timestamp metadata | `TemporalRerank` | ≥ 1 cue |
| R3 | relational cue with a graph provider | `GraphExpansion` | ≥ 1 cue |
| R4 | breadth cue | `CandidateExpansion` | ≥ 1 cue |
| R5 | definition intent | `HybridWeighted` | `paraphrase_score ≥ 0.6` |
| R6 | ambiguity | `HybridWeighted` | `ambiguity ≥ 0.5` |
| R7 | wide window requested | `RRF` | `top_k ≥ 20` |
| R8 | none of the above | `HybridWeighted` | — |

The plan is deterministic and serialisable: same features and same `top_k` give the same plan
(`dataclasses.asdict` round-trips through JSON). Where this build cannot execute a strategy it says so instead of
pretending: `TemporalRerank` needs no fusion swap (the recency boost already runs on every path) and
`GraphExpansion` degrades to the measured floor with `fallback_reason="graph_provider_unavailable"`, because there
is no graph store in the tree. The cost fields (`estimated_calls`, `estimated_latency_ms`) are `None` on purpose:
nothing here invents a number it did not measure.

**`gated` is explicit only and the default did not move.** `NAN_STRATEGY` names the strategy the transport uses
(`weighted` / `rrf` / `gated` / `keyword`); unset means `weighted`, an unknown value raises, and `NAN_FUSION`
remains the pre-T6 spelling of the same knob. On the tool path the strategy is explicit — `decide_plan` is library
API until `NAN_ROUTER` turns per-query routing on, and with it off nothing decides per query (see the next
subsection).

**No rerank saving is claimed.** `SmartRetrieval.smart_search` always reranks the head of the pool, and a strategy
only changes how the three signals are fused, so choosing `keyword` or `gated` here removes **zero** rerank
requests. The measured comparison (same corpus, same queries, `gated` against `weighted`) is in
`.scratch/evidence/T6/REPORT.md`; the card's hypothesis that gating saves rerank is not what the code does today.

#### Routing per query (`NAN_ROUTER`, off by default)

`src/query_features.py` extracts the query's own signals with regex and word counting — no network, no model, no
cache, no clock, no environment — and `gating.RuleRouter` feeds them to the same `R0`..`R8` table, so one query
carries one `rule_id` and one strategy instead of the whole process sharing a single variable:

```python
import gating, query_features

features = query_features.analyze("¿Dónde está definida NAN_API_KEY?")
features.has_identifier             # True
features.identifiers                # ('NAN_API_KEY',)
features.n_terms                    # 3
features.query_class                # 'lexical'
features.expected_candidate_count   # 'low'

gating.plan_for_query("¿Dónde está definida NAN_API_KEY?", top_k=10,
                      env={"NAN_ROUTER": "on"}).rule_id   # 'R1'
```

| Signal | Extractor | Feeds |
| :--- | :--- | :--- |
| `has_identifier`, `identifiers` | `SCREAMING_SNAKE`, `snake_case`, `dotted.path`, `--flag` | `R1` |
| `has_quoted_term`, `quoted_terms` | `"…"`, `` `…` `` | the candidate band (no rule keys on quotes) |
| `paraphrase_score` | definition particles and relational verbs, 0.0 without a cue | `R1`, `R5` |
| `temporal_cues` | "desde", "antes de", "últim\*", months, years | `R2` |
| `relational_cues` | "utilizan", "comparten", "relacionad\*", "mismo" | `R3` |
| `breadth_cues` | "todos", "cada", "enumera", "lista" | `R4` |
| `ambiguity` | no usable term (1.0) or a code token inside a definition question (0.5) | `R6` |
| `expected_candidate_count` | `low` / `medium` / `high` from the query's shape | nothing yet — a band, not a promise |

The five reference queries of `ADAPTIVE_RETRIEVAL.md` §3, measured per query (`.scratch/evidence/T12/routing.json`):

| Query (verbatim) | `rule_id` | Strategy | `fusion_strategy` |
| :--- | :--- | :--- | :--- |
| "¿Qué significa configurar la API key?" | `R5` | `HybridWeighted` | `weighted` |
| "¿Dónde está definida NAN_API_KEY?" | `R1` | `KeywordOnly` | `keyword` |
| "¿Qué cambió en la configuración desde octubre?" | `R2` | `TemporalRerank` | `weighted` |
| "¿Qué proyectos utilizan el mismo proveedor?" | `R5` | `HybridWeighted` | `weighted` |
| "Encuentra todos los recuerdos relacionados con este proyecto." | `R4` | `CandidateExpansion` | `weighted` |

Three facts the table does not hide:

- **A plain acronym is prose, not an identifier.** `API` does not set `has_identifier`; `NAN_API_KEY` does. Only
  separator-bearing forms count, which is exactly what makes row 1 decide `R5` and row 2 decide `R1`.
- **`R3` has nothing to expand over.** There is no graph store in the tree, so a relational query continues to
  `R5` — that is row 4. With `has_graph=True` the plan does pick `R3` and reports
  `fallback_reason="graph_provider_unavailable"`.
- **`R2` needs the pool's dates, not just the words.** On the tool path the transport reads the temporal view the
  candidates already carry, so the same query decides `R2` with metadata and `R8` without it — the documented
  inert case.

`NAN_ROUTER` is `off` by default: unset (or blank) means today's single plan, `on` routes each query, an unknown
value raises `ValueError` instead of being ignored, and `NAN_STRATEGY` / `NAN_FUSION` still outrank any inferred
rule, so an operator can always reproduce a run. The result contract and the tool list do not grow a key or a tool.

**In telemetry.** A routed call now records the decision: `strategy`, `fusion_name`, `rule_id` and
`outcome`, validated against a closed vocabulary (see [runtime telemetry](#optional-quality-fields-schema-version-2)).
That is attribution, not quality: it separates a routed run from an unrouted one in the log, while a token or a
price is still never written unless the provider reports it — so `tokens_in`/`tokens_out` stay absent on this
build, and any claim about which strategy is *better* still needs judged recall, not a log line.

**No recall claim.** The measured evidence is a routing table plus the fact that the chosen fusion changes the
order on a fixed pool (query 2: `[4, 3, 2, 1]` under `weighted`, `[1, 2, 3, 4]` under `keyword`); whether that
helps judged recall is unmeasured here. Cost is microseconds of regex per query, no extra request, no LLM, and
nothing new to install.

#### Normalising the signals (`convex`, `logodds`) — library-only, not yet measured

`WeightedFusion` adds `0.2 * keyword + 0.5 * semantic + 0.3 * rerank` over scores that do not share a scale:
`keyword_score` is a count of `LIKE` matches (0–16), the cosine can be negative, and the rerank lives in
`[0, 1]`. A count of 16 contributes `3.2` and beats any weight a cosine can earn. Two normalising twins put
the three signals on one scale first and then delegate the weighted sum to `WeightedFusion`, so the combiner
and the weights (`DEFAULT_W_KEYWORD` / `DEFAULT_W_SEMANTIC` / `DEFAULT_W_RERANK`) stay single-sourced:

| Strategy | `name()` | Normaliser | Shape of the job |
| :--- | :--- | :--- | :--- |
| `WeightedFusion` (default) | `Weighted(k=…, s=…, r=…)` | none — raw scores | you trust the three scales as they arrive |
| `ConvexFusion` | `Convex(Weighted(…))` | `normalize_convex`: min-max per query | cheap, but the pool defines the scale; one outlier compresses the rest |
| `LogOddsFusion` | `LogOdds(Weighted(…))` | `normalize_logodds(scores, k=1.0)`: logistic of the pool-standardised score | bounded and outlier-resistant; a ranking helper, not a calibrated probability |

Both normalisers keep the contract the rest of the pipeline relies on:

```python
from fusion import ConvexFusion, LogOddsFusion, normalize_convex, normalize_logodds

normalize_convex([])                    # []            — empty in, empty out
normalize_convex([7.0])                 # [0.5]         — one candidate is neutral, never NaN
normalize_convex([3.0, 3.0])            # [0.5, 0.5]    — an all-equal pool is neutral
normalize_logodds([0.0, 1.0, 2.0])      # [0.23, 0.5, 0.77]  — bounded, monotone, mean maps to 0.5

retriever = SmartRetrieval(provider=provider, fusion=ConvexFusion())
# or, for the outlier-resistant variant:
retriever = SmartRetrieval(provider=provider, fusion=LogOddsFusion())
```

Every value stays inside `[0, 1]`, a monotone transform never invents an order, ties stay ties, the output is
the same length as `keyword_scores` (a missing signal contributes the neutral `0.5` instead of truncating the
result), `k <= 0` raises instead of inverting a ranking, and no dependency is added — it is `math` only.

**The default is still the raw weighted one.** `convex` and `logodds` are not accepted by `--fusion`, the
`fusion` setting or `NAN_FUSION`: those still take `weighted` / `rrf` / `gated` / `keyword`, and an unknown value fails
loudly. Inject the instance through the library as above, or add the name to the harness when there is a
measurement to justify it. **They carry no benchmark numbers and this table is not a claim about quality**: the
ablation above measured `weighted`, `rrf`, `gated` and `keyword`, not normalisation. The falsifier is stated
with the proposal — same recall@1 with and without normalisation — and until it is run, “normalising helps” is
unmeasured, not established. Cost is O(n) over two passes, negligible next to the embedding round-trip.

### Read the numbers with their error bars

One run, a remote reranker: aggregates are stable, per-class numbers are not. The run-to-run range, the latency
tail, the scope, the degenerate union arm, the pooled ground truth and the two retracted numbers are in the record
— [section 8](docs/benchmark.md#8-the-ablation-record-error-bars-cache-and-two-retractions).

### Semantic candidate deduplication

Off by default (the card keeps it off until the `duplicadas` benchmark accepts it), and measured here as candidate
counts, not as ranking quality. Nothing in the pipeline asked whether two candidates were the same memory
reworded, so two paraphrases of one fact took two slots of `top_k`, inflated recall and pushed different evidence
out. The only dedup elsewhere is a content hash at write time, and a hash cannot see a paraphrase.

`src/dedup.py` adds the stage, after fusion and before tiers:

1. `normalize_tokens` folds case, accents and punctuation — `Configuración` and `configuracion` are the same
token before anything is compared.
2. `shingles` turns the token list into overlapping 3-token windows, so shared words are not enough: two sentences
built from the same vocabulary in a different order stay apart.
3. `minhash` gives a 64-integer signature per candidate from `hashlib`. Builtin `hash()` is salted per process,
so a duplicate set would collapse differently on every run; the signature is stable across `PYTHONHASHSEED`.
4. Banded LSH proposes the pairs and an explicit `jaccard` on the shingle sets decides them. The rule is the
cut, `jaccard >= threshold`; the signature saves comparisons and never votes. The band layout is derived from the
threshold (`rows = floor(log 0.5 / log threshold)`, so 3 rows / 21 bands at `0.8`) to keep false negatives
negligible, and it errs towards extra comparisons rather than missed duplicates.
5. Groups close transitively (A~B plus B~C put A and C together even when A~C is below the cut) and the highest
`hybrid_score` survives. An exact tie goes to the earlier candidate, so two runs over one pool cannot disagree.

```python
from dedup import SemanticDedup
from smart_retrieval import SmartRetrieval

SmartRetrieval(provider=provider)                                  # default: no dedup stage at all
SmartRetrieval(provider=provider, dedup=SemanticDedup())            # threshold from NAN_DEDUP_THRESHOLD or 0.8
SmartRetrieval(provider=provider, dedup=SemanticDedup(threshold=0.9))
```

Measured through `smart_search` on a synthetic 8-candidate pool with two paraphrase pairs (a fake in-process
provider, no network, no key; artifact `.scratch/evidence/T9/demo_output.json`):

| Cut | Candidates returned | Survivors |
| :--- | :--- | :--- |
| `dedup=None` (default) | **8** | all, duplicates included |
| `1.0` / `0.9` | 8 | nothing collapses |
| **`0.8` (default)** | **7** | paraphrase pair at Jaccard `0.875` collapses (id `2` suppressed, higher-score id `1` kept, `2.995` vs `2.961`); pair at `0.762` stays |
| `0.7` / `0.6` / `0.5` | 6 | also collapses the `0.762` pair — the documented risk of a low cut |

Five repeat runs returned the same survivor list, and a passthrough `keep_indices` that keeps everything
reproduces the `dedup=None` output exactly. Suppression, never rewriting: no key is added to the result
contract, and the keyword fallback path is untouched because it has no fusion stage to sit behind.

**What this does not claim.** No recall, Precision or nDCG number: the `duplicadas` judged scenario of
`BENCHMARK_PLAN.md §3` is not in the harness yet, so “dedup improves ranking” is unmeasured, not established.
The one visible side effect is intended — tiers describe the surviving pool, so a losing duplicate's removal
can lift a neighbour (`weak` → `soft` above).

### Contradiction detection by bi-temporal invalidation

Off by default (`invalidations=None`), deterministic, and no dependency: `json`, `os`, `re`, `time` and the token
normalisation the dedup stage already has. Two memories that disagree used to be returned side by side with no
hierarchy, no validity window and no record of why one stopped leading. `src/contradiction.py` adds the reading,
and it is a reading: nothing is deleted, and a search never records state.

**A closed vocabulary, not a score.** `VERDICTS` is exactly five names — `complementary`, `contradiction`,
`duplicate`, `temporal_change`, `unknown` — and each one maps to one relation (`related_to`, `contradicts`,
`duplicate_of`, `supersedes`, none). The weight is `1.0` exactly when the verdict may close an old memory's
window and `0.0` otherwise; it is not a calibrated confidence.

**A predicate key instead of a graph.** The key is `(subject_key, slot)`: `subject_key` is the token phrase before
the predicate verb (function words, negations, exclusive quantifiers and change markers removed) and `slot` is one
of four functional predicates where two values cannot both hold — `endpoint`, `language`, `path`, `version` — read
from the text itself (a URL, a filesystem path, a version literal, a language name). A pair whose predicate does
not normalise is `unknown`, never guessed.

| # | Signal | Verdict |
| :--- | :--- | :--- |
| C3 | different subject, or two different slots | `complementary` |
| C4 | same subject, same predicate, same value | `duplicate` (delegates to the dedup stage) |
| C1 | a negated predicate over the same subject and object, or an exclusive quantifier asserting another value | `contradiction` |
| C2 | a change marker in the later memory (`migrado`, `ahora`, `ya no`), or a later `created_at` | `temporal_change` |
| C5 | no predicate, no entity, no id, or a bare value difference with no marker and no dates | `unknown` |

**The reference pair of `MEMORY_INTELLIGENCE.md` §5.2, resolved.** *Memory A: “El usuario trabaja con Python.”*
/ *Memory B: “El usuario ha migrado su proyecto a TypeScript.”* → **`temporal_change`**, relation `supersedes`,
weight `1.0`, with the secondary `complementary` reading the design names (A stays citable for the earlier
period). A carries no negation and no exclusive quantifier, so it never claims Python was the only language;
B's `ha migrado` is a completed transition over the same subject and the same `language` slot. It is not a
contradiction, and dating the pair does not turn it into one — §5.2's falsifier does not fire.

**Bi-temporal, and read-only toward the store.** `valid_at` / `invalid_at` are valid time (when the old fact
started, when the new one took over) and `expired_at` is transaction time (when the reading was taken), so a
retroactive correction stays distinguishable from a real change. The state lives in `invalidations.json` beside
the caches — never in `engram.db`, which is opened `mode=ro` — and an entry is in force only when its
`invalid_at` has arrived: a superseding window that has not opened yet leaves the older memory leading. The
sidecar is read **once per search**; `smart_search` never writes it, and a missing, corrupt or wrong-shaped file
is an empty sidecar, never a failed search.

```python
from contradiction import InvalidationStage
from smart_retrieval import SmartRetrieval

SmartRetrieval(provider=provider)                       # default: no stage, output unchanged
SmartRetrieval(provider=provider, invalidations=InvalidationStage())   # sidecar from NAN_INVALIDATIONS_PATH
SmartRetrieval(provider=provider, invalidations=InvalidationStage(path="/srv/invalidations.json"))
```

Measured through `smart_search` on synthetic pairs (fake in-process provider, in-memory stores, no network, no
Engram; artifact `.scratch/evidence/T11/demo_output.json`). `top_k=1` is the column that says which memory is
suppressed *from the ranking* — the invalidated one is still returned, at `0.0`, whenever the width allows:

| Pair | Verdict | Default (`invalidations=None`) | Stage injected | `top_k=1` |
| :--- | :--- | :--- | :--- | :--- |
| reference pair, no dates | `temporal_change` | `1` `1.716` → `2` `1.335` | `2` `1.335` → `1` **`0.0`** | `1` → `2` |
| reference pair, dated 20 d / 2 d | `temporal_change` | `4` `1.275` → `3` `1.081` | `4` `1.275` → `3` **`0.0`** | `4` → `4` |
| reference pair, superseding date still in the future | `temporal_change` | `5` `1.639` → `6` `1.335` | unchanged — **window not open** | `5` → `5` |
| negation of the same predicate | `contradiction` | `7` `1.974` → `8` `1.265` | `8` `1.265` → `7` **`0.0`** | `7` → `8` |
| exclusive predicate, different value | `contradiction` | `9` `1.650` → `10` `1.016` | `10` `1.016` → `9` **`0.0`** | `9` → `10` |
| same value, same predicate | `duplicate` | `12` `0.970` → `11` `0.858` | unchanged | `12` → `12` |
| different subject (`proyecto Alpha` / `Beta`) | `complementary` | `13` `1.350` → `14` `0.778` | unchanged | `13` → `13` |
| different slot (language vs endpoint) | `complementary` | `15` `1.716` → `16` `0.475` | unchanged | `15` → `15` |
| bare value difference, no dates | `unknown` | `17` `1.716` → `18` `1.016` | unchanged | `17` → `17` |
| no predicate at all | `unknown` | `19` `1.454` → `20` `0.754` | unchanged | `19` → `19` |

Only the two binding verdicts move anything, and they move exactly one number: the earlier memory's
`hybrid_score` becomes `0.0`. Its raw `keyword_score` stays readable, the result contract keeps its ten keys, the
ordering key is still `hybrid_score`, and the keyword fallback path is untouched because it has no fusion score
for the stage to scale. Five repeat runs over the same pool returned the same list, and a passthrough `factors`
returning `1.0` reproduces the default output exactly. One measured consequence is intended: `tiers()` is a
per-query distribution, so the zeroed memory joins it and can lift a neighbour (`soft` → `smart` in the test
fixture).

**What this does not claim.** No recall, Precision or nDCG number: the `contradictorias` judged scenario does not
exist in `bench/queries.jsonl` (the harness holds `lexical` 25 / `paraphrase` 25 / `conceptual` 25), so “the
verdict improves ranking” stays a hypothesis. The rules are closed English/Spanish lexical patterns over four
slots: a pair outside them is `unknown`, and how often that happens on a real corpus is unmeasured. Without
dates the pair is ordered by the call, so a decision is asymmetric when the change verb sits in only one of the
two memories — the reason `unknown` is the default and not a forced verdict.

### Temporal relevance from the store's own timestamps

`MemoryFactors` has always decayed scores with a 30-day half-life, and until this unit it could not run: the
candidate read ordered by `created_at` but never selected it, no candidate carried a timestamp, and `boost`
returned `1.0` for every row. A factor that is always `1.0` is invisible in a benchmark, so the recency path
could not be measured at all. Two columns now reach the factor and nothing new reaches the result:

1. `EngramSource.candidates` projects `created_at` and — only when the schema declares it — `updated_at` into a
   frozen `TemporalFields` under the single key `_temporal`. The raw columns are not left on the row, so a
   candidate dict gains that one prefixed key and no data column it never asked for.
2. `MemoryFactors.boost` reads that view through the clock it already received (one instant per search) and
   uses `updated_at or created_at`: an edited memory decays from its last edit. The pre-existing bare
   `timestamp` key still works, so an older caller keeps its numbers.
3. `SmartRetrieval._apply_contract_keys` drops every `_temporal`-prefixed key before the defaults are merged,
   so the result contract is byte-identical — semantic path, keyword fallback and degraded path alike.

`updated_at` is verified, not assumed: the read asks `PRAGMA table_info(observations)` once per instance and
omits the column when it is absent, which is exactly the shape of the scratch store (`created_at`, `deleted_at`)
and of any Engram build older than the column. `created_at` stays mandatory because the read has always ordered
by it and the tool path reports its absence as diagnosable schema drift. A NULL, an absent `updated_at` or an
unparseable value never becomes a date: the view carries `None`, and the factor is exactly `1.0`.

Measured through `candidates` → `smart_search` with a fixed clock (`2025-06-01T00:00:00Z`), a constant in-process
provider and no network, so the only thing that can move the ordering is the decay. **Before** is the code as
committed, **after** is this build over the same fixtures; artifact `.scratch/evidence/T10/demo_output.json`:

| Fixture | Before | After |
| :--- | :--- | :--- |
| Byte copy of the scratch store (`created_at`, no `updated_at`) | order `[4, 5, 3]`, boosts all `1.0` | order `[4, 5, 3]`, boosts `0.0315` / `0.0315` / `0.0315` — the factor runs, uniformly, because the fixture's rows were written minutes apart |
| Same rows, `created_at` spread over stated ages | order `[4, 3, 5]` | order `[3, 5, 4]` — the 400-day-old top match (`keyword_score 3.0`) falls to last (`boost 9.7e-05`) behind the 2-day-old one (`0.9548`) |
| Previous row plus `updated_at` (id `4` edited 2 days ago, id `3` 300 days ago) | order `[4, 3, 5]` | order `[4, 5, 3]` — `updated_at` moves id `4` back to first (`0.9548`) and sinks id `3` (`0.000977`) despite its fresher `created_at` |

The third row is the precedence rule made observable: the same rows and the same `created_at` values give
`[3, 5, 4]` with the created dates alone and `[4, 5, 3]` once the edits count. Every returned result carried
exactly the ten contract keys in both arms.

**What this does not claim.** No recall, Precision or nDCG number: the `temporal` judged scenario of
`BENCHMARK_PLAN.md §3` is not in the harness, so “temporal scoring improves ranking” is measured as ordering
only, not as retrieval quality. The card's own risk is visible in row two — aggressive decay can bury stable
documentation (the 400-day-old row keeps its `keyword_score 3.0` and still scores last). That is a trade this
unit makes observable, not a retrieval gain: whether the trade is right is what a judged `temporal` scenario has
to answer, and until it does the half-life stays the documented 30 days rather than a tuned number.

### Late interaction (MaxSim) — an optional extra that installs nothing

Off by default, modelled on MaxSim/ColBERT, and **not** the core path. `src/late_interaction.py` implements the
RAGatouille `_colbert_score` formula in the standard library: every (query token, document token) pair gets a dot
product, `max` over the document's tokens, `sum` over the query's tokens. Nothing is loaded, trained, fetched or
read out of a vector database — the token vectors arrive from the caller, because a bi-encoder cannot produce
them: `Provider.embed` returns one vector per *text*, while late interaction scores per *token*.

```python
maxsim(Q, D) = Σ_{q ∈ Q} max_{d ∈ D} (q · d)
```

```python
from late_interaction import LateInteractionReranker, maxsim      # no optional import, no install

maxsim([[1.0, 0.0], [0.0, 1.0]], [[0.5, 0.5], [1.0, 0.0]])        # 1.5, hand-computable
LateInteractionReranker().rerank_tokens(query_tokens, documents)  # [{"index": 1, "score": 1.8}, ...]
LateInteractionReranker(provider=provider).rerank(query, docs)     # only if provider.token_vectors exists
```

**The contract, and its degenerate cases.** `rerank_tokens` returns the provider contract — exactly `index` and
`score`, best first, ties broken by index — so it drops into the same slot a `Provider.rerank` answer does. An
empty side scores `0.0` instead of raising or producing a `NaN`; a document that produced no tokens stays in the
output at `0.0` rather than vanishing, because hiding a candidate is `top_k`'s job. A dimension mismatch, a
ragged token block or a non-finite coordinate is rejected with a `ValueError` that names the two dimensions: a dot
product between two vector spaces is a wrong answer, and trimming it to the common prefix would return a number
nobody can compare. `name()` is `LateInteraction(maxsim)` and `rerank_fingerprint()` is
`LateInteraction(maxsim):maxsim`, the two identities a cache key and a telemetry row already distinguish.

**Capability decides activation.** `NAN_RERANKER` is `provider` (the shipped default) or `maxsim`, and an unknown
value raises instead of quietly rerunning the default. `LateInteractionReranker` only scores with MaxSim when the
provider in hand declares `token_vectors`; a provider that embeds whole texts keeps its own `rerank`, so a
provider without the capability leaves the shipped path exactly as it was. The `late-interaction` extra in
`pyproject.toml` is declared and **empty** — `colbert-ai`, `torch` and `faiss` are what the original needs and
what this deliberately does not.

**How it is selected.** `SmartRetrieval(reranker="maxsim")` or `NAN_RERANKER=maxsim`; the constructor argument
wins over the environment, and unset, blank or `provider` leave the engine identical to the provider — same one
rerank call, same cache key, same scores. With `maxsim` requested from a provider without `token_vectors` the
selection degrades to `provider` and says so both ways: a `RuntimeWarning` naming the variable, the provider and
the missing capability, and `retriever.reranker_fallback_reason == "provider_without_token_vectors"`. No result
key is added or removed, and no score moves. The score cache is asked with the *engine* rather than the provider,
so MaxSim scores are cached under `LateInteraction(maxsim):maxsim:<provider fingerprint>` and a provider's cached
score can never be replayed as a MaxSim one.

```python
SmartRetrieval(provider=nan)                      # shipped path: NAN_RERANKER unset -> provider
SmartRetrieval(provider=nan, reranker="maxsim")   # needs provider.token_vectors, else warns and degrades
```

**Measured through `smart_search`.** Same query, same three candidates, same keyword and semantic signals; only
the reranker arm moves. Fake in-process provider, in-memory stores, no network — artifact
`.scratch/evidence/T15/wiring_output.json`. The provider's canned rerank is `0.25`, `0.75`, `1.25` by position;
MaxSim's are per-token coverage:

| Content | keyword | semantic | rerank (`provider`) | hybrid (`provider`) | rerank (`maxsim`) | hybrid (`maxsim`) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `doc a` | `0.500` | `1.000` | `0.250` | `0.675` | `1.400` | `1.020` |
| `doc b` | `0.500` | `1.000` | `0.750` | `0.825` | `1.800` | `1.140` |
| `doc c` | `0.500` | `1.000` | `1.250` | `0.975` | `1.000` | `0.900` |

Order `provider`: `doc c > doc b > doc a`; order `maxsim`: `doc b > doc a > doc c`. The provider arm made one
whole-text rerank call and asked for no token vectors; the MaxSim arm made no rerank call and asked for token
vectors twice, once with `role="query"` and once with `role="document"`. The keyword fallback is untouched by
both (`tier: keyword`, `rerank_score 0.0`). With the engine defaulted instead of selected, `smart_search`,
`find_related` and the rerank cache file are byte-identical to the code before this seam existed — the
differential in `.scratch/evidence/T15/differential_stdout.diff` is the three new attributes and nothing else.

**Measured: MaxSim is not pooled cosine.** Synthetic unit vectors, a 2-token query (`[1,0]`, `[0,1]`) and three
documents, scored by `maxsim` and by the single-vector baseline (mean the tokens, cosine the means) — artifact
`.scratch/evidence/T15/demo_output.json`:

| Document | Token vectors | Pooled cosine | MaxSim |
| :--- | :--- | ---: | ---: |
| A: one topic, repeated | `[0.8, 0.6]`, `[0.8, 0.6]` | `0.989949` | `1.400000` |
| B: both topics, one per token | `[1.0, 0.0]`, `[0.6, 0.8]` | `0.948683` | `1.800000` |
| C: one query token only | `[1.0, 0.0]`, `[1.0, 0.0]` | `0.707107` | `1.000000` |

Pooled cosine ranks `A > B > C`; MaxSim and `rerank_tokens` rank `B > A > C`. The reversal is the point: A's mean
vector *is* one topic, so a single-vector score loves it, while B answers each query token with a different
document token and only a per-token score can see that. Empty query tokens, empty document tokens and both empty
measure `0.0`; five repeat runs returned the same list; the process loaded no `torch`, `faiss` or `colbert_ai`.

**What this does not claim.** No retrieval-quality number of any kind. `maxsim` is four lines of arithmetic here
and there is **no trained late-interaction model and no late-interaction benchmark in this repository**, so the
table above is an ordering of three synthetic documents, not a result: nothing says MaxSim ranks real memories
better, and the synthetic fixture was built to make the disagreement visible, which is exactly why it cannot
measure one. The frozen baseline (`semantic` recall@1/5/10 `0.660/0.840/0.920` at T1) is context for a later
comparison, not a column this unit touches — with the engine defaulted the search path is byte-identical, as the
differential above shows. Nor is it cheap: O(query tokens × document tokens) per document in pure Python, tens of
thousands of multiplications for a 200-word document, declared before anyone adopts it. The card lists this unit
last for that reason. One more consequence of the formula, stated rather than discovered: `maxsim` returns a sum of
dot products, so it is **unbounded** and lives on a different scale than a provider's rerank score; under the
shipped `weighted-raw` fusion its `0.3` weight is therefore not comparable to the provider's — a reason to keep the
default, and a reason the normalising fusions exist. The two synthetic tables in this README disagree about which
document is best, which is exactly why neither is evidence: they show the mechanism, not a ranking quality.

### Interchangeable candidate stores — a seam, not a second read

`src/candidate_store.py` makes the candidate *source* substitutable. `Candidate` is one frozen value object
(`id`, `title`, `content`, `score`, `metadata`); `CandidateStore` is a `runtime_checkable` protocol with `name`,
`last_error`, `is_available()`, `search(query, top_k)`, `add`, `upsert` and `delete`. Three adapters ship in
`CANDIDATE_SOURCES`, and `resolve_candidate_source()` picks one by name or by `NAN_CANDIDATE_SOURCE`, defaulting
to `engram`:

| Adapter | What it reads | Writes |
| :--- | :--- | :--- |
| `engram` (default) | `EngramSource.candidates` — the same OR-joined term query, `deleted_at` filter and `keyword_score DESC, created_at DESC` order; `last_error` mirrored from the read | refused: Engram is the system of record |
| `memory` | a dict of candidates; **zero** dependencies, no sqlite file, no environment | `add` / `upsert` / `delete` |
| `caller` | a list the caller already holds, read by reference and never mutated | refused: the list belongs to the caller |

**It is one read, not two.** `EngramCandidateStore.search` delegates to `EngramSource.candidates` and mirrors its
`last_error`, so the wrapped read returns exactly the rows `EngramSource` returns today, and "nothing found"
stays distinguishable from "the store is broken". Duplicating that SQL would have been worse than having no
protocol, which is what the proposal says outright.

**The contract, including the degenerate cases.** Best score first, and a tie keeps the store's own deterministic
order: insertion order for `memory`/`caller`, the SQL's `created_at` tie-break for `engram`. An empty query, a
query with no term of three characters, `top_k <= 0` and an unreadable store all return `[]` and never raise.
`scores` are store-local term-match counts (one point per match in `title` and one in `content`, per term), so
`memory` and `caller` score the same rows with the same numbers as `engram` — a test pins that equality, so a drift
in either term policy fails instead of a swapped store quietly returning different values. Writes on a read-only
adapter raise `ReadOnlyCandidateStoreError` and leave `last_error` explaining why; `memory.add` refuses a duplicate
id atomically and `upsert` is the verb that replaces.

**No mandatory vector database, and nothing optional at import time.** `OPTIONAL_VECTOR_MODULES` names the packages
this module must never import — `faiss`, `hnswlib`, `pgvector`, `psycopg`/`psycopg2`, `qdrant_client`, `chromadb` —
and a test checks `sys.modules` in a clean interpreter. An adapter over any of them is a factory you register:
`register_candidate_source("qdrant", factory)` imports its client inside that factory, and `replace=True` is
required to override a shipped name. `dependencies` stays `[]`.

```python
from candidate_store import resolve_candidate_source, Candidate

store = resolve_candidate_source()               # NAN_CANDIDATE_SOURCE, else engram
store.search("worktree isolation", top_k=5)      # [Candidate(id=2, score=3.0, ...), ...]
resolve_candidate_source("memory", candidates=[Candidate(id=1, content="notes")]).search("notes")
```

**Measured: the same query, two stores.** Four sqlite rows (three live, one soft-deleted) in a throwaway temp
directory and the same three live rows in memory; `query_terms` keeps `["worktree", "isolation"]`. Artifact
`.scratch/evidence/T16/demo_output.json`:

| id | `engram` score | `memory` score | `caller` score |
| :--- | ---: | ---: | ---: |
| `1` | `3.0` | `3.0` | `3.0` |
| `2` | `3.0` | `3.0` | `3.0` |
| `3` | `1.0` | `1.0` | `1.0` |

Same candidates, same scores, and the soft-deleted row 4 absent from all three. Order differs only inside the tie:
`engram` returns `2, 1, 3` (`created_at DESC`), the list-backed stores `1, 2, 3` (insertion order) — the documented
per-store tie-break, not a disagreement about score. Both read-only adapters refused `add` with
`ReadOnlyCandidateStoreError` and a `read_only:` `last_error`; `is_available()` answered every adapter without a
socket; and the process loaded none of `OPTIONAL_VECTOR_MODULES`.

**Wired into the transport, byte-identically.** `tools/mcp/jai_context_retrieval_mcp.py` asks
`resolve_candidate_source_name()` once per call, before any read, and builds the store with `get_candidate_store()`:
for `engram` it wraps the same `get_engram_source()` the server already had — one open, one read, no second
connection — and for any other name it takes the registry entry. `candidate_row()` converts a `Candidate` back into
the row dict the ranking pipeline consumes, key order included (`id`, `title`, `content`, `keyword_score`, then the
store's `_temporal` view), which is why the default path is byte-identical rather than merely equivalent.
`smart_search` reads its pool through the store; `find_related` keeps resolving the observation itself from Engram
— a candidate store is not a row store — and takes only the *pool* from the configured source. The telemetry
`source` field is unchanged for the default (`engram_db`) and names the adapter otherwise (`memory_store`,
`caller_store`). A typo raises `ValueError` out of the tool call: `except ValueError: raise` in front of the read's
handlers, so a misconfiguration is never reported as a degraded Engram read. `NAN_USE_ENGRAM_CANDIDATES=false`
still disables the automatic pool read whatever the source is.

**Measured: default-path differential against HEAD.** `git archive HEAD` extracted to a temp tree, the same
fixture database and the same clean environment (keyword provider, every credential variable removed, caches
`off`), ten arms through `run_smart_search`/`run_find_related`: `top_k=5`, wider `top_k` with the over-fetch, a
no-match query, a single term, `NAN_POOL_WIDTH=2`, `NAN_USE_ENGRAM_CANDIDATES=false`, an unavailable store path,
`NAN_CANDIDATE_SOURCE` blank, `find_related(obs_id=1)`, and the `find_related` pool row list itself. Artefacts
`.scratch/evidence/T16/differential_{base,new}.json` and `differential.diff`: **4734 bytes each, empty diff, empty
stderr**. A second fixture whose `title`/`content` columns carry `NULL` diffs empty too
(`differential_null*.json`), which is why `Candidate.title`/`content` pass a `NULL` through instead of rewriting it
as `""`. `memory`, `caller` and the loud unknown-value failure are new behaviour with no HEAD counterpart; they are
pinned by tests, not by the differential.

**What this does not claim.** No retrieval-quality change and no recall number: this is storage
interchangeability, measured as "the same question reaches the same candidates with the same scores through either
store", not a benchmark — and the frozen baseline (`semantic` recall@1/5/10 `0.660/0.840/0.920` at T1) is context
for a later comparison, not a column this unit moves. `score` is a term-match count, not a similarity, and it is
not comparable across stores with different term policies or across queries.

### Parallel source fan-out — order by declaration, not by finish

`src/parallel.py` fans the candidate sources of a `CandidateStore` seam out over threads and returns **one
`SourceResult` per source, in the order the sources were declared**. `NAN_PARALLEL_SOURCES` (default `1`) sets the
width, and `1` is the sequential path: a plain loop, no thread, no executor. The module is standard library only
(`threading` / `concurrent.futures`), `dependencies` stays `[]`, and no result key, tool signature or MCP tool
changes — the transport does not call it, so a stale value in the environment cannot move a tool result.

```python
from parallel import parallel_search, resolve_parallel_sources

resolve_parallel_sources()                       # NAN_PARALLEL_SOURCES, else 1 (sequential)
results = parallel_search([store_a, store_b], "worktree isolation", top_k=10, timeout=0.5)
[(r.name, r.index, r.status, [c.id for c in r.candidates]) for r in results]
```

**What the adapter decides, and what it refuses to decide.** Order is identity, not timing: a fast source that
finishes first does not move up, and a slow one does not move down, so two runs of the same sources return the same
list. It does **not** merge: `candidate_store` states that a store's score is a local signal, not comparable across
stores, so fusing two sources' rows here would invent a number the caller never asked for. Each result carries
`name`, `index` (its declared position, so two sources sharing a name stay distinguishable), `status`, `candidates`
and `error`; the caller fuses with the fusion it already chose.

| `status` | Meaning |
| :--- | :--- |
| `ok` | the source answered; `candidates` is what it returned, possibly empty |
| `error` | the source raised, or reported through `last_error`; its own rows survive in `candidates` |
| `timeout` | it was still running when the fan-out's deadline expired; its rows are discarded, not waited for |
| `cancelled` | the pool never started it before the deadline; it really was cancelled, and it never ran |

**The deadline belongs to the fan-out, not to a source.** `timeout` bounds the whole call, so a slow source cannot
multiply the wall time by the number of sources; sources still running when it expires are `timeout`, sources the
pool never started are `cancelled`, and both verdicts are decided in declaration order so two runs agree. A Python
thread cannot be interrupted, so an already-running source is *abandoned*: its result is thrown away, it cannot
affect the returned order, and the store's own request timeout still governs it. `cancelled` is kept distinct from
`timeout` precisely because one never ran. Adding a `timeout` sends even a one-source-at-a-time fan-out through the
pool — a plain loop cannot abandon an overrun, and a `timeout` that silently did nothing would be a lie; default
arguments (`max_workers=None`, `timeout=None`, `NAN_PARALLEL_SOURCES=1`) create no thread at all.

**One failing source is one failing source.** A source that raises becomes `status="error"` with
`"RuntimeError: …"` in `error`; a source that reports a failed read through `last_error` — the protocol's own
way — becomes `error` too, **with the rows it did return**, because a partial read is not a swallowed one. Neither
cancels, reorders nor empties the other sources. Empty stays empty and is not an error: no sources returns `[]`, a
source with nothing to say returns `ok` with `candidates=()` and `error=None`, and the query and `top_k` are passed
through untouched — what an empty query means is the store's business.

**Measured: synthetic scheduling, and nothing else.** Fake sources with controlled sleeps in a temp-free in-process
demo (`.scratch/evidence/T18/demo.py`, output `demo_output.json`, 3 runs per arm, medians; artifact
`.scratch/evidence/T18/REPORT.md`). Three sources with sleeps `0.20 / 0.02 / 0.10 s`:

| Arm | Completion order | Returned order | Median wall time |
| :--- | :--- | :--- | ---: |
| `max_workers=1` (the default) | `a, b, c` | `a, b, c` | `331.4 ms` |
| `max_workers=2` | `b, c, a` | `a, b, c` | `202.8 ms` |
| `max_workers=3` | `b, c, a` | `a, b, c` | `202.0 ms` |

Two equal `0.12 s` sources: `245.4 ms` sequential vs `125.2 ms` with two workers — the `N`-equal-sources case, where
the fan-out costs the slowest source instead of the sum. The deadline arm: two sources (`0.60 s` and `0.01 s`) with
`timeout=0.15` returned in `155.3 ms` as `timeout` + `ok`; the same pair with one worker returned `timeout` +
`cancelled`, and the second source's `search` was never called.

Read those numbers as **scheduling only**. They are fake sources sleeping on purpose, in one process, with no
provider, no endpoint and no Engram read: no retrieval-quality claim, no real-endpoint latency claim and no
throughput claim follows from them. The card's own reason for keeping this at P2 stands — with `top_k=10` and one
provider, p95 is dominated by the rerank, not by the wait between sources, so this adapter is preparation for a
multi-source pool, not a measured speed-up of today's single-source path.

### Memory relations — one budgeted hop, no graph database

`src/memory_graph.py` is a sidecar of *lightweight relations*: one `sqlite3` file of
`relations(src_id, dst_id, kind, weight, valid_from, invalid_at)` beside the caches, indexed by `src_id` and by
`dst_id`, so an adjacency read is two indexed `IN (...)` queries. Two closed vocabularies, both from
`MEMORY_INTELLIGENCE.md` §5.5/§5.7: the seven **kinds of thing** (`person`, `project`, `experience`, `event`,
`decision`, `concept`, `fact` — the label of *why* two memories are connected, not a node type) and the seven
expected **relation kinds** (`mentions`, `about_person`, `in_project`, `precedes`, `supersedes`, `contradicts`,
`consolidated_into`). A name outside either list raises, like `RELATED_REASONS`.

`find_related` gains exactly one option. `relationships=None` — the default — reads nothing. Inject a
`MemoryGraph` and the direct neighbourhood is followed by **one** hop, budgeted by §5.5: `weight >= 0.5`, at most
`3` additions per direct fact and `2·top_k` in total, in the rank order of the direct results and
highest-weight-first inside one fact — so an opted-in result set is the `top_k` direct items followed by at most
`2·top_k` more, and nothing the first stage returned is dropped or reordered. The hop reads the adjacency of the
*direct* ids only, so a second hop is impossible by construction, a cycle cannot duplicate or loop, and a
neighbour missing from the pool cannot be invented — `find_related` has no row store. Every read is sorted by
`(-weight, kind, src_id, dst_id)`, so two graphs built in different insertion orders expand identically.

**The result dictionary does not grow a key.** An expanded item carries the same four keys (`id`, `title`,
`content`, `similarity`) as a direct one, and its `similarity` is the one the stage already computed for it. §5.5
suggests an `expansion_source` marker; §5.8 freezes the dictionary this repository returns, so the attribution
travels in `related_diagnostics["expansion"]` (`facts`, `candidates` read, `added`, `per_fact`, `total`,
`min_weight`) instead. A failing graph is recorded there and swallowed (§5.9): the direct neighbourhood is still a
complete answer, and the `KeywordProvider` path returns before any graph is touched, exactly as before.

**Measured, through the public interface.** `.scratch/evidence/T17/` — the scratch Engram fixture
(`.scratch/engram.db`, read-only, six live observations) as the pool, a deterministic in-process hashing embedder
so the latency is the hop and not an endpoint, `top_k=3`, `25` timed runs after a warm-up:

| Arm | Result ids | Added | Relations read | Allowed by budget | Median |
| :--- | :--- | ---: | ---: | ---: | ---: |
| before (`relationships=None`) | `2, 3, 6` | — | — | — | **0.019 ms** |
| after, sparse graph | `2, 3, 6, 4` | **+1** | `2` | `4, 1` | **0.099 ms** |
| after, dense graph | `2, 3, 6, 4, 5` | **+2** | `6` | `4, 5, 1` | **0.103 ms** |

The dense arm reads six relations, the per-fact budget lets three through (`2 → 4`, `2 → 5`, `2 → 1`) and the
pool keeps two: `1` is the observation being expanded from, and no corpus row exists for it. The sparse arm proves
the hop is single: `4` was added, `4 → 5` is recorded, and `5` never appears, because an added fact is never
read again. Both arms leave the direct prefix identical, the key set identical, the sidecar's bytes unchanged and
`engram.db` untouched.

**What this does not claim.** No recall number and no ranking change: this is *contextual expansion* — items the
first stage could not reach — measured as added items, read budget and latency, not a benchmark. The frozen
baseline (`semantic` recall@1/5/10 `0.660/0.840/0.920` at T1) is the frame a later comparison uses, not a column
this unit moves. Relations are *recorded*, never inferred here: nothing in this module decides that two memories
share a person or a project — that is the curation step's job, and an empty sidecar expands nothing.

```python
import os

from memory_graph import MemoryGraph
from smart_retrieval import SmartRetrieval

path = os.path.expanduser("~/.engram/smart-retrieval/memory_graph.sqlite3")
graph = MemoryGraph(path)
graph.add(1, 6, "in_project", weight=0.9)      # curation: this records, it never infers
graph.close()

retriever = SmartRetrieval(provider=provider, relationships=MemoryGraph(path, read_only=True))
retriever.find_related(1, top_k=5)             # direct neighbours + one budgeted hop
```

### Optional score explanation (`NAN_EXPLAIN`, off by default)

A `hybrid_score` is a product of several stages and four numbers, so when a result moves there is nothing in a
result that says *which* stage moved it. The explanation is a debugging answer to that, and it lives **outside**
the frozen result contract: with `NAN_EXPLAIN=1` each ranked result grows one `score_parts` object, and with the
variable unset — or holding anything but `1` — the result has exactly the ten contract keys it always had.

```bash
export NAN_EXPLAIN=1      # opt-in; unset it and the contract is the ten keys again
```

| Part | What it is |
| :--- | :--- |
| `keyword` | the first-stage keyword score for this candidate (`keyword_score`) |
| `semantic` | the cosine similarity of query and content (`semantic_score`) |
| `rerank` | the reranker's score for this candidate (`rerank_score`), `0.0` outside the rerank depth |
| `fusion` | the fusion stage's own output, **before** the two multipliers |
| `memory_boost` | the recency/trust multiplier `MemoryFactors.boost` returned, in `[0, 1]` |
| `invalidation` | the bi-temporal multiplier, `1.0` unless an `InvalidationStage` is injected |
| `hybrid` | the score the ranking used (`hybrid_score`) |

The invariant is the arithmetic, and it is checked against the result's own keys rather than restated:

```text
fusion = 0.2·keyword + 0.5·semantic + 0.3·rerank     # the defaults in fusion.DEFAULT_W_*
hybrid = fusion × memory_boost × invalidation        # what the boost loop computed
```

The product holds for every strategy. The weighted sum is the default `weighted` fusion's own arithmetic; under
`rrf` (rank-only), `gated` (one of the two above, per query) or `convex`/`logodds` (normalised signals) `fusion` is
that strategy's output, which is exactly what makes the field worth reading — it names the number the strategy
produced, not a formula re-derived here.

Two details worth knowing before reading a table of these numbers:

- **`fusion` is pre-boost.** The result's own `fusion_score` key keeps its pre-existing meaning — the post-boost
  score, equal to `hybrid_score` — so the explanation is the only place the raw fusion output is visible. That is
  deliberate: the frozen keys do not move, and the diagnosis happens in the new object.
- **A path that fused nothing says so with identity multipliers.** On the `KeywordProvider` fallback and on the
  degraded exit, `semantic`, `rerank` are `0.0`, `memory_boost` and `invalidation` are `1.0`, and `fusion` equals
  the keyword score the ordering key already holds. A search that returns before ranking anything (no content, no
  vector from the store) has no components to report and returns the ten keys untouched even with the flag on.

**What it carries, and what it must never carry.** Numbers the stages already computed: no raw query, no id, no
credential, no endpoint, no free text. Every value is a `float` and the key order is fixed, so two runs over the
same data serialise the same bytes. Telemetry is unchanged: the optional quality fields are a closed vocabulary, and
no explanation reaches the event log.

**What this is not.** It is not a retrieval-quality gain and it moves no ordering, no score and no other key: the
same query returns the same `hybrid_score` for the same candidate with the flag on and off. It is explainability
for debugging a ranking, and it is claimed as nothing else.

```python
import os
from smart_retrieval import SmartRetrieval

os.environ["NAN_EXPLAIN"] = "1"
retriever = SmartRetrieval(provider=provider, store=store)
for result in retriever.smart_search("modelo de embeddings", candidates):
    print(result["hybrid_score"], result["score_parts"])
```

## Design

Small composable pieces, each independently testable:

| Piece | File | What it does |
| :--- | :--- | :--- |
| `SmartRetrieval` | `src/smart_retrieval.py` | public API; wires the pieces below |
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
| `ContextRetrieval` | `src/jai_context_retrieval.py` | the context memory/wiki facade: delegates both tools unchanged and adds `JAI_CTX_MODE=read` (default, writes nothing) / `full` (writes only its own wiki and provenance sidecars), plus three side channels: `provenance()` (with `source_path` and both timestamps), `context_links()` (backlinks and 3+ term unlinked mentions) and `record_invalidations()` (`supersedes: <id>` markers → `invalidations.json`) |
| MCP server | `tools/mcp/jai_context_retrieval_mcp.py` | stdio server exposing both tools to Pi / Gentle Shell |

Deliberate non-goals, so the shape stays a library and not a platform: the ones listed in [What it deliberately
does not do](#what-it-deliberately-does-not-do), and no required dependency at any scale — the `openai` SDK is
optional because the fallback is pure standard library.

`SMART_THRESHOLD` / `SOFT_THRESHOLD` still exist as constructor arguments so existing callers keep working, but
they are **deprecated and unused**: a fixed absolute cut is exactly the failure mode the per-query tiering
replaced. Setting them changes nothing.

## Tests

```bash
python -m pytest -q
```

**991 tests.** The suite runs with **no** `NAN_API_KEY` set — the KeywordProvider path is fully covered.

## License

MIT — see [LICENSE](LICENSE).
