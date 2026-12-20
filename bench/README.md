# Benchmark lab

The in-repo lab for `rhizoma` (`rhizoma_core`; the legacy import `smart_retrieval` stays as a shim). Every arm ranks **the same candidate pool** from the same inputs, so the only difference between arms is the route. The product CLI is `rhiz` (legacy alias `jai-ctx`); the env family is `RHIZOMA_*` with the legacy chain `JAI_CTX_*` > `NAN_*` > default.

## Corpus

| Fact | Value |
| :--- | :--- |
| Observations (`corpus.jsonl`) | **70** |
| Queries (`queries.jsonl`) | **79** — 25 `lexical`, 25 `paraphrase`, 25 `conceptual`, plus 4 judged scenarios |
| Judged classes | `duplicadas`, `temporal`, `contradictorias`, `abstention` — one query each |
| `top_k` | 10 |
| Rerank depth | 20 candidates per query |

The class set is derived from the corpus (`query_classes`), in order of first appearance — never hardcoded. `bench/audit_queries.py` derives its class list the same way and proves paraphrases share no content word:

```bash
python3 bench/audit_queries.py
```

**Abstention scores 0.0 on every arm.** The harness metrics (`recall@k`, `mrr@k`, `ndcg@k`) all ask "was a judged target retrieved?", and every metric returns `0.0` when `relevant_ids` is empty. The abstention query lowers every arm's mean by the same amount; it is a fixture for a future abstention metric, not a quality statement.

## Arms

| Arm | What it is |
| :--- | :--- |
| `keyword` | `SmartRetrieval` with `KeywordProvider` — the fallback behavior, no network |
| `semantic` | `SmartRetrieval` with a semantic provider and `WeightedFusion` |
| `semantic-b` | the same arm against a second embeddings endpoint (only when one is declared — see [Two embedding endpoints](#two-embedding-endpoints-in-one-run)) |
| `engram` | a replica of Engram's first-stage retrieval using SQLite FTS5 (trigram) |
| `engram+vectors` | Engram candidates, re-ranked by cosine similarity only |
| `engram+pipeline` | Engram candidates through the full `SmartRetrieval` pipeline (semantic + rerank + fusion) |

**Acceptance rule:** `engram+pipeline` must beat both `engram` and `keyword` overall, must not regress the lexical class, and should beat `semantic` — or the result is published with its reason, never tuned until it wins.

**The Engram stage ceiling:** the LEGO composition inherits the recall limits of the first stage. If the FTS5 `MATCH` does not return a relevant document in its candidate set, no reranker can recover it. This ceiling is reported as `recall@40` of the Engram stage.

## Running

```bash
python3 bench/run_benchmark.py                 # full run: publishes results/latest.* and summary.json
python3 bench/run_benchmark.py --arms engram,semantic,keyword
python3 bench/run_benchmark.py --dry-run       # print the plan, send nothing
python3 bench/run_benchmark.py --offline       # keyword-only path
python3 bench/make_charts.py                   # rebuild the SVGs from results/summary.json
```

### Budget: the bench must not throttle its own owner

A full run fires several hundred HTTP calls at one shared endpoint that answers `429 Too Many Requests` when its per-key rate limit is exceeded. The bench therefore paces remote calls with a token bucket, on by default:

| Knob | Default | Meaning |
| :--- | :--- | :--- |
| `--rpm` / `NAN_BENCH_RPM` | **10** | remote HTTP requests per minute (the flag wins; `--rpm 0` disables pacing explicitly) |
| `--max-minutes` / `NAN_BENCH_MAX_MINUTES` | **45** | budget window for the run's expected duration |
| `--allow-long-run` | — | required to start when the estimate exceeds the window |
| `--dry-run` | — | print the plan and exit without sending anything |
| `--continue-on-throttle` | — | keep going after a `429` instead of aborting (the run stays non-evidence) |

The default was lowered from 20 after a real run still throttled at 20 rpm, and now sits at a sixth of the documented 60 req/min cap because the account is shared with a human: a run that takes the whole budget is a benchmark that stops the owner from working.

**The first `429` ends the run.** The refused request is counted per arm and per capability, every later request raises `RequestThrottled` before it is built, and the run writes `results/scratch.*` (throttle report + `aborted` details) and exits with code **3**, never `0`. A throttled run never overwrites the committed `latest.*` evidence, and `bench/aggregate_runs.py` refuses to fold one into a distribution. Loopback endpoints (`localhost`, `127.0.0.0/8`, `::1`) are never paced — a local server has no shared budget.

### Know the cost before it is spent

Rerank is one call per query, so the rerank count decides whether a run fits the shared budget. Every run prints one estimate line at start-up (`estimate: N requests (E embed + R rerank), ... at 10 rpm`), and the artifacts carry the observed cost per arm and per capability. `--dry-run` prints the resolved arms, each arm's endpoint host only, the per-arm request counts and the estimate, then exits `0` having sent nothing.

If the estimate exceeds the window, the run refuses to start and asks for `--allow-long-run`. `--offline` drops only the `semantic` arm: the three LEGO arms are gated on `NAN_API_KEY`, not on `--offline`, so in a shell that already exported the key they still spend the remote budget — use `env -u NAN_API_KEY` for a truly offline run.

## Two embedding endpoints in one run

A local-versus-remote embeddings decision needs both arms over the same queries, the same candidate pool and the same session. Declare a second endpoint and the run builds `semantic-b` next to `semantic`:

```bash
export NAN_API_KEY="<rerank key>"
python3 bench/run_benchmark.py \
    --embed-base-url-b http://127.0.0.1:8000/v1 \
    --embed-model-b qwen3-embedding
```

Both arms embed against their own endpoint and share the rerank endpoint, so the embeddings are the only variable. The flags fall back to `NAN_EMBED_BASE_URL_B` / `NAN_EMBED_MODEL_B` / `NAN_EMBED_API_KEY_B` — benchmark-only variables the provider never reads. The run gains an **Embedding endpoint A/B** table (quality metrics plus mean/p50/p95 latency per arm) and writes `results/ab.md` / `results/ab-summary.json`, leaving the committed `latest.*` evidence alone. The embedding cache keys on the endpoint that produces the vectors, so one arm can never answer with the other's embeddings.

## Per-query records

The full report (`results/latest.json`, and the `ab.json` / `scratch.json` variants) carries a `per_query` section: one record per (arm, query) with the ranking in rank order, the ground truth, latency and any error. Together they are enough to recompute `recall@k`, `mrr@k` or `ndcg@k` for every `k` and to compare two arms query by query **after** the run, without spending the budget a second time. An arm that raised keeps its record with `error` set and `retrieved` empty: a failed query is a result. `summary.json` carries no `per_query`, so the committable artifact stays small.

## Offline paired evaluation

`bench/paired_eval.py` runs offline: no provider, no network, no new candidate. It reads `per_query`, rebuilds each query's candidate pool as the union of the recorded rankings, and replays that pool through one named fusion strategy (`weighted`, `rrf`, `gated`, `convex`, `logodds`, `keyword` — imported, never re-implemented):

```bash
python3 bench/paired_eval.py --artifact bench/results/scratch.json            # Markdown on stdout
python3 bench/paired_eval.py --artifact bench/results/scratch.json --dry-run  # plan only
```

Per strategy it reports the six quality metrics and a paired bootstrap of `(strategy - baseline)` at 95% (`--seed 42`, `--iterations 10000`), so a delta is a paired statement about *these* queries. Excluded queries are counted, never averaged in as zero. Output is deterministic and never touches published evidence. Exit codes: `0` report produced, `2` refused (malformed artifact, unknown strategy, baseline not among the replayed strategies).

**What it cannot prove:** nothing about candidate generation (the pool is whatever the run already retrieved), nothing about live latency, nothing about a fresh run.

## Other evaluation tools

All offline, stdlib-only, seeded (deterministic per `--seed`, default 42; only latency is a machine measurement). None makes a comparative percentage claim against any external benchmark.

| Script | What it measures |
| :--- | :--- |
| `memory_eval.py` | a long-horizon conversational memory scenario (six sessions, 22 documents, 4 queries): `current_fact_hit@k`, `obsolete_recovered@k` (lower is better), `conflict_resolved`, `missed`, `tokens_consumed`, latency, plus LongMemEval-shaped `ability_slices` and the keyword-path abstention rule |
| `agent_sim_eval.py` | the agent-simulation instrument (S6): 5 agents, 30 simulated days, 10 000 memories by default / 100 000 via `--sizes`, with contradictory, stale, identity-change and pending-intent families plus context-limit pressure; measures retrieval accuracy, old-information recovery, contradiction resolution, consolidation quality, token consumption (context builder's accounting), latency and agent isolation — own-scenario numbers only |
| `reflection_eval.py` | the observational reflection/dreaming pass: resolution accuracy per family, idempotency, provenance and history retention, through `memory_reflection.reflect` and `MemoryManager` |
| `metamorphic_eval.py` | six metamorphic relations over retrieval, budget, scope and supersession (MR-1..MR-6); exit 0 only when all pass |
| `mutation_check.py` | seeded stdlib AST mutants of a module: killed/survived counts, mutation score with a Wilson 95% interval, survivor backlog |
| `stats_compare.py` | paired bootstrap CI + two-sided permutation test over two paired per-query metric vectors, with a verdict |
| `defect_bank.py` | ten seeded faults, each proven detected by the same invariant check on the healthy and the faulted implementation |
| `scaling_bench.py` | the exhaustive keyword scan (candidate build + ranking) p50/p95 per corpus size — the linear-scan scaling curve |
| `keyword_index_bench.py` | the exact keyword index (`src/keyword_index.py`) vs the exhaustive scan per size: p50/p95 both arms, build time, speedup, and exact top-k correctness against the exhaustive reference |
| `local_perf_bench.py` | local-first performance instrument (audit-v020 S1/S8): own scenario at 10 000 / 100 000 memories — cold/warm cache p50/p95, peak RSS, CPU, Gaia consolidation time, EmbeddingStore hit/miss counters; offline keyword arm by default, optional loopback `--embed-url` / `--rerank-url` measured through the shipped provider with a strict retriever (dead endpoint exits 1, never relabelled) and a disclosed stub rerank — own-scenario numbers only; real local semantic latency stays open until a real local server is measured |
| `gaia_eval.py` | Gaia 30-day validation instrument (audit-v020 S2): own seeded scenario over 30 memory cycles — duplicates removed, contradictions detected, obsolete retired, false positives, restores needed, important info lost (must be 0 and is reported honestly), consolidation time, footprint vs budget — own-scenario numbers only; the real 30-day production run on real memories stays open |

```bash
env -u NAN_API_KEY python3 bench/memory_eval.py
env -u NAN_API_KEY python3 bench/agent_sim_eval.py                  # 10 000 memories, ~1 s
env -u NAN_API_KEY python3 bench/agent_sim_eval.py --sizes 10000,100000
env -u NAN_API_KEY python3 bench/reflection_eval.py
env -u NAN_API_KEY python3 bench/metamorphic_eval.py
env -u NAN_API_KEY python3 bench/mutation_check.py \
    --module src/context_builder.py --test-target tests/test_context_builder.py
python3 bench/stats_compare.py --a results/a.json --b results/b.json
env -u NAN_API_KEY python3 bench/defect_bank.py
env -u NAN_API_KEY python3 bench/scaling_bench.py
env -u NAN_API_KEY python3 bench/keyword_index_bench.py --sizes 500,2000,8000,16000,32000,64000
env -u NAN_API_KEY python3 bench/local_perf_bench.py
env -u NAN_API_KEY python3 bench/gaia_eval.py
```

**Keyword index guarantees.** The index's scores are exactly the shipped `keyword_score` (bench tokenizer and stopwords reproduced verbatim and pinned equal), so correctness is exact top-k id equality against the exhaustive reference. The index is opt-in (`SmartRetrieval(keyword_index=True)`), default off, with no persistence — it is derived state, rebuildable from the corpus. Read the bench's caveats before quoting a speedup: the two arms are not symmetric by design (the exhaustive arm times the whole per-query retrieval, the index arm times `KeywordIndex.search` only), and the end-to-end gain is diluted by the shared candidate build the index does not replace.

### Agent-simulation instrument: method and limits (S6)

`agent_sim_eval.py` simulates five agents over thirty days and measures the shipped
components — `SmartRetrieval` + `KeywordProvider` with the `agent` scope filter for
retrieval, `contradiction.decide`/`invalidations_from_decisions`/`resolve_invalidations`
at a pinned instant for contradiction resolution, `MemoryManager.consolidate` over the
episodic/long-term adapters on a temporary ledger for consolidation quality, and
`context_builder.build_context` for token consumption under a budget — against its own
seeded scenario (stale chains, assert/deny contradictions, identity changes, pending
intents, filler to the requested size; the filler is lexically disjoint from every probe
query, asserted at build time). Method and the measured numbers with their limits are
recorded in [docs/benchmark.md](../docs/benchmark.md) §35. Limits, in short: own-scenario
numbers only, no published-corpus quality claim; offline keyword path only (no semantic
arms, no key); token figures are the context builder's chars/4 heuristic, not a model
tokenizer; the contradiction rules are lexical patterns over closed vocabularies, so a
different seed changes names and values, never verdicts; quality is size-invariant in this
scenario by construction (disjoint filler), so corpus size moves the latency, not the
quality figures; latency is the only machine-measured value and varies run to run.

## Product-evolution instruments

The measurement instruments shipped by the product-evolution wave, one line each — all offline and stdlib-only, except the expansion evaluation, which needs the local omlx embeddings server (`http://127.0.0.1:8082/v1`, model `Qwen3-Embedding-8B-4bit-DWQ`, by default; rerank stays offline-stubbed because no local rerank endpoint is verified):

| Script | What it measures | Command |
| :--- | :--- | :--- |
| `pipeline_loss_diag.py` | loss decomposition of the `engram+pipeline` arm on the published 79-query corpus: first-stage ceiling at the pool width the arm uses (40 and 100), recall after the semantic stage, recall after rerank/fusion, per class | `env -u NAN_API_KEY python3 bench/pipeline_loss_diag.py` |
| `expansion_eval.py` | paired candidate-expansion evaluation (baseline vs expansion, per query class) on the published corpus against the local omlx embeddings server | `env -u NAN_API_KEY python3 bench/expansion_eval.py` |
| `parallel_scoring_bench.py` | sequential vs thread vs process scoring arms over synthetic vector pools, with the measured crossover (threads do not scale under the GIL; processes cross over at ~5 000 docs) | `env -u NAN_API_KEY python3 bench/parallel_scoring_bench.py` |
| `efficiency_bench.py --growth` | the complexity mode: per-hot-path growth ratios (N → 2N) of the retrieval hot paths, each stated with its `path:line` cost class | `env -u NAN_API_KEY python3 bench/efficiency_bench.py --growth` |

## Judged oracle

`bench/judged_scenarios.jsonl` + `bench/judged_oracle.py` define the judged-oracle contract and the paired measurement plan for baseline-vs-candidate comparison (3-run median rule, stats_compare verdict, honest caveats). See [oracle.md](oracle.md).

## Results

| Artifact | What it is |
| :--- | :--- |
| `results/latest.md` / `latest.json` | the published measurement record |
| `results/summary.json` | the committable summary (no `per_query`) |
| `results/fusion_comparison.md` | fusion strategies, measured |
| `results/ablation.svg`, `results/by_class.svg` | charts, rebuilt by `make_charts.py` |
| `results/ab.*` | two-endpoint A/B runs (never overwrite `latest.*`) |
| `results/scratch.*` | subset, degraded or throttled runs (never publishable) |

## Structure

- `run_benchmark.py` — the main runner.
- `engram_engine.py` — a standalone SQLite FTS5 replica of Engram's engine.
- `corpus.jsonl` / `queries.jsonl` — the corpus and the queries with ground truth.
- `judged_scenarios.jsonl` / `judged_oracle.py` — the judged oracle and its scorer.
- `paired_eval.py`, `memory_eval.py`, `agent_sim_eval.py`, `reflection_eval.py`, `metamorphic_eval.py`, `mutation_check.py`, `stats_compare.py`, `defect_bank.py`, `scaling_bench.py`, `keyword_index_bench.py`, `local_perf_bench.py`, `gaia_eval.py` — the evaluation tools above.
- `pipeline_loss_diag.py`, `expansion_eval.py`, `parallel_scoring_bench.py`, `efficiency_bench.py --growth` — the product-evolution instruments above.
- `aggregate_runs.py` — folds runs into a distribution (refuses throttled ones).
- `audit_queries.py` — class audit; proves paraphrases share no content word.
- `rate_limit.py` — the token-bucket pacing and throttle accounting.
- `test_*.py` — the bench's own tests (part of `testpaths`, also runnable explicitly):

```bash
python -m pytest bench/test_paired_eval.py
```