# Natural-corpus bound bench — measured report

Generated 2026-12-22T14:45:09+0100 · Python 3.12.16 · macOS-27.2-arm64-arm-64bit

Instrument: `bench/natural_corpus_bench.py`. Both arms run the same public `EngramSource.candidates` over the same corpus with `top_k=10000` (above the corpus size, so the compared lists are the FULL match sets, not just the top 10). The bound's cold build is timed and tracemalloc-measured on a fresh source, outside the timed loop. Offline, stdlib only, fixed seed (42).

## Corpus

- Source: **engram_store_snapshot** — shipped Engram store /Users/javitxy/.engram/engram.db, snapshotted through SQLite's backup API into a temp file before measuring (a live writer cannot mutate it mid-run)
- Observations: **679**
- Queries: **79** (`bench/queries.jsonl`, the published natural set)

## Equivalence (full result sets)

- Queries checked: **79**
- Exact matches (byte-equal full lists): **79**
- Divergences: **0**

## Engagement (audit S1 decline gate)

- Bound engaged: **4** · declined to the LIKE OR-join: **75**
- Engaged queries: `CI/CD pipelines delivery`, `asyncio and concurrency`, `Kubernetes orchestration`, `Executing many operations simultaneously without pausing`

### Self-check (the instrument's correctness gate)

- Whole-token terms must ENGAGE the bound: PASS (5 sampled of 10 eligible, scanned 39 tokens)
  - `000084`: engaged=True, byte-equal=True, results=1
  - `000042`: engaged=True, byte-equal=True, results=1
  - `0002`: engaged=True, byte-equal=True, results=10
  - `0015`: engaged=True, byte-equal=True, results=3
  - `0009`: engaged=True, byte-equal=True, results=3
- Substring terms must DECLINE to SQL: PASS (5 sampled of 10 eligible)
  - `0001` (proper substring of `000125`): declined=True, byte-equal=True, results=13
  - `0000` (proper substring of `000084`): declined=True, byte-equal=True, results=29
  - `007ef0547b900a257a3d60b0977a183d1ae540` (proper substring of `007ef0547b900a257a3d60b0977a183d1ae5408d`): declined=True, byte-equal=True, results=1
  - `0018a69f1f9d69` (proper substring of `0018a69f1f9d6925`): declined=True, byte-equal=True, results=2
  - `0001` (proper substring of `000166`): declined=True, byte-equal=True, results=13

## Latency (measured, this run)

| Arm | p50 | p95 | mean | min | max |
| :--- | ---: | ---: | ---: | ---: | ---: |
| bound OFF (LIKE OR-join) | 10.421 ms | 18.088 ms | 10.963 ms | 4.209 ms | 19.470 ms |
| bound ON (indexed) | 11.118 ms | 18.550 ms | 11.098 ms | 0.999 ms | 20.139 ms |

Engaged queries only (n=4): off p50 6.327 ms / p95 15.710 ms · on p50 2.445 ms / p95 5.576 ms

Speedup (off/on): p50 0.94x · p95 0.98x

## Build and memory

- Cold index build: **322.525 ms** (fresh source, first build, never mixed into per-query latency)
- Peak memory during build (tracemalloc): **23.87 MiB** (retained after build: 23.87 MiB)
- Index: 679 rows, 20252 distinct tokens, 20252 postings lists

## Amortization

- One-time build cost: **322.525 ms**
- Total measured saving over 79 queries: **-10.721 ms** (mean -0.136 ms/query)
- Amortization point: **not reached within 79 queries** — the cumulative saving never recoups the one-time build cost on this corpus/query mix

## Correctness

- Byte-equality on every query: PASS
- Self-check (engage whole-token / decline substring): PASS
- Overall: **PASS**

Every number above was measured in this run; latencies are machine measurements and vary run to run. Reproduce with `timeout 600 .venv/bin/python bench/natural_corpus_bench.py < /dev/null`.
