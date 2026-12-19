# Efficiency profile and efficient usage

Tracked record for the `efficiency-pass` feature (spec S3): the Big-O profile of the
retrieval and memory hot paths with `path:line` citations, the measured microbench numbers
from `bench/efficiency_bench.py`, the telemetry record, and practical efficient-usage
guidance. Baseline: branch `feature/efficiency-pass` at HEAD `2931a23` (E1 `01a89ad`
ontology caches, E2 `2931a23` identity memo + bench).

Evidence labels follow the house rule: `verified` (checked against the current source or a
command output in this repo), `documented` (the shipped code, settings or docs say so),
`inferred` (our reasoning). Own-scenario measurements are labelled as such. No comparative
percentage claims are made anywhere in this record (S18).

## 1. Big-O profile of the hot paths

All citations verified against the current source at HEAD `2931a23` (`verified`).

### Ontology (`src/memory_ontology.py`)

- Cached ancestor closures. `_closure_cache` maps every type key to its full ancestor
  closure, self included; `_ancestor_closure` (`src/memory_ontology.py:526`) walks the
  parent graph once per type with a seen-set (`src/memory_ontology.py:526-541`).
  `is_subtype` (`src/memory_ontology.py:672`) reads the cached closure of the child and
  answers with one set membership (`src/memory_ontology.py:693-697`): O(1) after one lazy
  closure walk per type per schema version. An unknown type on either side is a loud
  `OntologyValidationError`; a type outside the closure is `False`, never silently `True`
  (`verified`).
- Cached topological order. `_order_cache` (`src/memory_ontology.py:513`) holds the
  computed order; `types_in_order` recomputes lazily only when the cache is empty
  (`src/memory_ontology.py:699-712`), so every later call returns the identical cached
  tuple — O(1) per call after the first computation per schema version.
- Invalidation on every mutation. `register_type` drops both caches on both branches
  (update and new registration: `src/memory_ontology.py:660`, `src/memory_ontology.py:669`)
  via `_invalidate_type_caches` (`src/memory_ontology.py:515`). `from_dict` builds a fresh
  `cls()` whose caches start empty, so its direct assignments never need invalidation
  (`src/memory_ontology.py:1101-1107`) (`verified`).
- `validate_relation` (`src/memory_ontology.py:862`) uses exactly these cached paths:
  domain/range checks call `is_subtype` (`src/memory_ontology.py:898`,
  `src/memory_ontology.py:907`) and the record emission iterates `types_in_order()`
  (`src/memory_ontology.py:931`) — no per-call closure walk or order rebuild remains on
  the validation path (`verified`).

### Identity (`src/memory_identity.py`)

- `IdentityRegistry.resolve` (`src/memory_identity.py:320`) is a `canonical_key` call plus
  one dict lookup (`self._bindings.get(key)`, `src/memory_identity.py:329-330`): O(1) dict
  membership, with the surface form normalized through the memo below (`verified`).
- `canonical_key` (`src/memory_identity.py:123`) is memoized in a bounded LRU cache: the
  pure normalization core `_normalize` carries `@lru_cache(maxsize=CANONICAL_KEY_CACHE_SIZE)`
  with `CANONICAL_KEY_CACHE_SIZE = 4096` (`src/memory_identity.py:104-120`). Input
  validation and the blank refusal run outside the cache in `canonical_key` itself
  (`src/memory_identity.py:152-157`), so error inputs keep raising the exact loud
  `ValueError`s on every call and are never cached as values; an evicted entry recomputes
  to the same key because the rule is pure (`verified`).
- `IdentityGraphPort` (`src/memory_identity.py:592`) canonicalizes each edge endpoint and
  node id through `_canonical_endpoint` → `canonicalize_key` against the registry
  (`src/memory_identity.py:646-656`): per-edge O(1) canonicalization (one memoized
  normalization plus one dict lookup for a registered surface form), resolve-only, inert
  by default (`verified`).

### Keyword index (`src/rhizoma_core.py`, `src/keyword_index.py`)

- The retriever carries a single-slot, content-keyed pool cache: `_keyword_index_cache`
  is `(content_key, KeywordIndex)` (`src/rhizoma_core.py:426-431`). The content key — the
  `(id, title, content)` posting fields per row — is recomputed from the current pool on
  every search (`src/rhizoma_core.py:660-663`), so an entry can only ever match a pool
  whose postings are identical: a hit reuses the built index (no rebuild), a new pool
  replaces the slot. The key recomputation is O(rows) per search; the index build happens
  only on a miss (`src/rhizoma_core.py:665-672`) (`verified`).
- `KeywordIndex.search` (`src/keyword_index.py:321`) uses partial top-k selection when
  `top_k` is smaller than the hit set: a size-`top_k` min-heap finds the threshold overlap
  count and `heapq.nsmallest` picks the best `top_k` candidates — O(hits log k), never a
  full sort of the hit set (`src/keyword_index.py:340-366`, `src/keyword_index.py:391-393`)
  (`verified`).
- The index is opt-in: the `keyword_index` constructor parameter defaults to `False`
  (`src/rhizoma_core.py:198`, `src/rhizoma_core.py:426`); the default keyword path is
  unchanged when the flag is off (`documented`).

### Engram candidates (`src/sources.py`)

- `EngramSource.candidates` (`src/sources.py:156`) runs one `LIKE` per (term, column):
  terms are capped at 8 (`src/sources.py:193`) and each contributes a `title`/`content`
  match (`src/sources.py:201-212`). The scan is a full scan, O(rows × terms) in the worst
  case — SQLite evaluates the OR-joined `LIKE`s row by row (`verified` for the code shape;
  the full-scan cost is `inferred` from the query shape, no index exists on `title`/`content`).
- The connection is cached per instance (`self._conn`, `src/sources.py:53`, opened once in
  `_get_connection`, `src/sources.py:95-106`) and the `PRAGMA table_info(observations)`
  column set is read once per instance and cached (`self._columns`, `src/sources.py:59`,
  `src/sources.py:111-133`) — a search over many rows pays both costs once (`verified`).

### Dedup (`src/dedup.py`)

- `find_duplicates` (`src/dedup.py:214`) proposes pairs with banded LSH: 64 MinHash
  signatures are split into bands and only candidates sharing a band are ever compared
  (`src/dedup.py:244-255`). The pairwise comparison is quadratic only inside a bucket
  (`src/dedup.py:258-261`); every proposed pair then passes an explicit `jaccard` cut
  (`src/dedup.py:158`, `src/dedup.py:263-267`) — LSH proposes, Jaccard decides. Groups are
  closed transitively with union-find (`src/dedup.py:269-272`) (`verified`).

### Fusion, context builder, working memory

- Fusion ranks scores with one `sorted` per score list inside `fuse`
  (`src/fusion.py:23-36`): O(n log n) per fusion, n = candidate count (`verified`).
- `build_context` (`src/context_builder.py:133`) deduplicates with set membership:
  `seen_ids`/`seen_contents` (`src/context_builder.py:185-186`) answer each check in O(1)
  (`src/context_builder.py:199`, `src/context_builder.py:203`) (`verified`).
- L0 working memory is a bounded `OrderedDict` with LRU eviction: `capacity` defaults to
  128 (`src/memory_stack.py:296`), entries live in an `OrderedDict`
  (`src/memory_stack.py:303`) and reads refresh position with `move_to_end`
  (`src/memory_stack.py:325`) — O(1) read/evict operations (`verified`).

## 2. Measured numbers — `bench/efficiency_bench.py` at HEAD `2931a23`

Own-scenario synthetic microbenchmark (`verified` — observed output of the command below
run at HEAD `2931a23` on this machine). These are per-call timings of the shipped
operations in isolation: no retrieval-quality claim, no comparative percentage claim
(S18). Latency is a machine measurement and varies run to run; the seed makes the inputs
repeatable, not the clock. Cyclic GC is disabled around the timed loops.

Exact command (defaults: seed 42, sizes 64,256, repeats 2000):

```bash
env -u NAN_API_KEY .venv/bin/python bench/efficiency_bench.py
```

Observed JSON values (avg/p50/p95 in ms; p50/p95 formulas match `run_benchmark.py`):

Identity arm — 12 curated surface forms × 2000 repeats = 24 000 `canonical_key` calls;
6 registered entities, 15 surface forms × 2000 repeats = 30 000 `resolve` calls:

| Operation | calls | avg_ms | p50_ms | p95_ms |
| :--- | :--- | :--- | :--- | :--- |
| `canonical_key` | 24 000 | 7.6e-05 | 8.3e-05 | 8.4e-05 |
| `resolve` | 30 000 | 0.000114 | 8.4e-05 | 0.000125 |

Ontology arm, size 64 (seed 42; 15 `is_subtype` pairs × 2000 repeats = 30 000 calls;
31 `types_in_order` calls; 4 triples × 200 repeats = 800 `validate_relation` calls):

| Operation | calls | avg_ms | p50_ms | p95_ms |
| :--- | :--- | :--- | :--- | :--- |
| `is_subtype` | 30 000 | 0.000246 | 0.000209 | 0.000292 |
| `types_in_order` | 31 | 0.026781 | 4.2e-05 | 0.000625 |
| `validate_relation` | 800 | 0.001714 | 0.001417 | 0.001709 |

Ontology arm, size 256 (same seed/repeats; 10 `types_in_order` calls):

| Operation | calls | avg_ms | p50_ms | p95_ms |
| :--- | :--- | :--- | :--- | :--- |
| `is_subtype` | 30 000 | 0.000251 | 0.000208 | 0.000292 |
| `types_in_order` | 10 | 0.800796 | 8.3e-05 | 8.007083 |
| `validate_relation` | 800 | 0.001255 | 0.001042 | 0.001458 |

First-call vs cached hit for `types_in_order`: the avg includes the one-time computation
call; the p50 is the cached-hit value. At size 256 the p95 (8.007083 ms) is that one-time
computation call itself (10 calls, so the p95 index is the maximum), and the cached-hit
mean derived from the observed values — (10 × 0.800796 − 8.007083) / 9 ≈ 9.7e-05 ms —
matches the observed p50 of 8.3e-05 ms (`inferred` arithmetic on observed values). At
size 64 the same shape holds: avg 0.026781 ms (one-time computation included) versus a
p50 of 4.2e-05 ms for the cached hits. `is_subtype` stays flat between sizes 64 and 256
(0.000246 → 0.000251 ms avg), consistent with O(1) set membership independent of closure
depth (`inferred` from the observed flatness).

## 3. Telemetry record

Observed telemetry record (class B historical; observed in-session from the telemetry
review, reported here as-is): 28 real calls over 8 days.

- `smart_search` p95: 4526 ms; `find_related` p95: 16024 ms (remote rerank is the latency
  source; embeddings run on local omlx per the installed settings).
- Global: avg 3105.4 ms, p95 7416.3 ms; degraded 0.0%.
- Empty results 17.9% — all five empty results come from one 2026-12-04 minute, historical.
- Log size 8.7 KB — no compaction needed.
- Formal verdict: `insufficient` (< 50 calls) per the telemetry-review skill gates — these
  numbers are a record, not a published health verdict.

## 4. Efficient-usage guidance

Verified facts, cited:

- Local omlx embeddings preset ships in `pi/rhizoma/settings.example.json`:
  `embedBaseUrl` `http://127.0.0.1:8082/v1`, `embedModel`
  `Qwen3-Embedding-8B-4bit-DWQ`, plus the retrieval `embedInstruction` (`documented`).
  Remote rerank on NaN is the measured latency source (telemetry record §3).
- Embedding and rerank caches persist across runs: `cachePath`
  (`~/.engram/smart-retrieval/embeddings.json`) and `rerankCachePath` (null → derived
  sibling next to the embedding cache). A leading `~` is expanded at path resolution
  (`src/stores.py:90-102`, `src/stores.py:105`) — a warm store never re-embeds or
  re-reranks documents it has already seen (`documented`).
- Defaults worth knowing: `rerankDepth` 20 and `topK` 10 (`pi/rhizoma/settings.example.json`);
  `timeoutSeconds` 30 and `maxRetries` 2 bound the network calls (`documented`).
- `keyword_index=True` is the measured opt-in speedup for the keyword branch (default
  off, `src/rhizoma_core.py:198`). Observed in-session `keyword_index_bench.py` run at
  sizes 500,2000,8000: `correctness: true`, index p50 speedup ~58.2x, retrieval-level p50
  ~1.14x / p95 ~1.09x — the end-to-end gain is diluted by the shared full-corpus
  candidate build the index does not replace, and the figures are run-to-run (observed
  in-session record).
- Telemetry review loop: `python3 tools/telemetry/telemetry_tool.py report|queries|paths|compact`
  (`documented`; the tool is local-only material, git-ignored).

## 5. How to extend

A new hot path gets a number before it gets a claim: measure it with an
`bench/efficiency_bench.py`-style offline microbench (own-scenario label, deterministic
inputs, no quality claim) or with the canonical bench (`bench/run_benchmark.py` per
`bench/README.md`) when the claim touches retrieval. Record the observed output here or in
the local `docs/benchmark.md`, label every fact `verified`/`documented`/`inferred`, and
never make a comparative percentage claim (S18). Cite `path:line` for every structural
statement so the next reader can re-verify it against the current source.