# Benchmark Results

This directory contains the benchmarking suite for the `rhizoma` module (`rhizoma_core`; the legacy module name `smart_retrieval` stays importable as a shim) and the LEGO composition. The product CLI is `rhiz` (legacy alias `jai-ctx`); the env family is `RHIZOMA_*` with the legacy chain `JAI_CTX_*` > `NAN_*` > default. No measured number below changed with the rebrand.

## Arms

- `keyword`: Pure keyword search using `SmartRetrieval` with `KeywordProvider`. This is the fallback behavior.
- `semantic`: The current default semantic arm using `SmartRetrieval` with `NaNProvider` and `WeightedFusion`.
- `semantic-b`: The same arm against a second embeddings endpoint. Present only when one is declared (see
  [Two embedding endpoints in one run](#two-embedding-endpoints-in-one-run)).
- `engram`: A replica of Engram's first-stage retrieval using SQLite FTS5 (trigram).
- `engram+vectors`: The LEGO composition where Engram (first stage) provides candidates, which are then re-ranked using cosine similarity (semantic only).
- `engram+pipeline`: The full LEGO composition where Engram (first stage) provides candidates, which are then processed by the full `SmartRetrieval` pipeline (semantic + rerank + fusion).

## Ablation Study & Acceptance Rule

The ablation measures whether the LEGO composition actually pays off. It is allowed to say no: an arm
that loses is published with its reason, never tuned until it wins.

**Acceptance Rule:**
`engram+pipeline` must beat BOTH `engram` and `keyword` overall, must not regress the lexical class, and should beat `ours` (the `semantic` arm) — or we must explain why it cannot.

### Key Finding: The Engram Stage Ceiling
The LEGO composition inherits the recall limitations of the first-stage retriever. If the Engram FTS5 `MATCH` does not return a relevant document in its initial candidate set, the subsequent semantic and reranking layers cannot recover it. This "ceiling" is reported as `recall@40` of the Engram stage.

## Usage

Run the benchmark:
```bash
python3 bench/run_benchmark.py
```

Run specific arms:
```bash
python3 bench/run_benchmark.py --arms engram,engram+vectors,engram+pipeline,semantic,keyword
```

See what a run will cost before it costs anything:
```bash
python3 bench/run_benchmark.py --dry-run
```

Run offline (keyword only):
```bash
python3 bench/run_benchmark.py --offline
```

### `--offline` with the 79-query corpus and an exported `NAN_API_KEY`

`--offline` drops only the `semantic` arm. The three LEGO arms (`engram`, `engram+vectors`,
`engram+pipeline`) are gated on `NAN_API_KEY`, not on `--offline`, so in a shell that already
exported the key they are still configured and still spend the remote budget. At the 79-query
corpus the plan is **474 paced requests → ~47.4 min at the default 10 rpm**, which is longer than
the default **45**-minute window: the run refuses before sending anything and exits **2** with the
`estimate ... exceeds the ... min budget window` error. Nothing is spent. The remedies are the
documented knobs:

| Remedy | Command | Effect |
| :--- | :--- | :--- |
| Unset the key | `env -u NAN_API_KEY python3 bench/run_benchmark.py --offline` | keyword arm only (`keyword` is the only arm built), no remote request, no over-window plan |
| Raise the window | `python3 bench/run_benchmark.py --offline --max-minutes 60` | the ~47.4 min plan fits; the LEGO arms run at 10 rpm |
| State the intent | `python3 bench/run_benchmark.py --offline --allow-long-run` | start over the default window, same pacing |
| Faster pacing | `python3 bench/run_benchmark.py --offline --rpm 20` | ~23.7 min, at twice the share of the account's rate limit |

None of these changes how any query is scored or how metrics are computed; they decide which
arms run and how long the run is paced. The plan is visible before any decision with `--dry-run`.

## Query classes

`queries.jsonl` holds **79** queries: the original 75 (25 `lexical`, 25 `paraphrase`, 25
`conceptual`) plus four appended, judged scenario queries — one per class — whose lines the
baseline's own digest pins as untouched. The four new judged classes are:

| Class | Queries | What the judged query exercises |
| :--- | ---: | :--- |
| `duplicadas` | 1 | two corpus documents answer the same question; either id is a judged target |
| `temporal` | 1 | a current-state question, judged against the document that states the current value |
| `contradictorias` | 1 | a question two documents answer in conflicting terms; one id is the judged preference |
| `abstention` | 1 | no document in the corpus answers it; `relevant_ids: []` |

The class set is **derived from the corpus** (`query_classes`), in order of first appearance in
`queries.jsonl` — `lexical`, `paraphrase`, `conceptual`, `duplicadas`, `temporal`,
`contradictorias`, `abstention` — never hardcoded. That is the order `metadata.classes` and the
**By Query Class** table use: for a new run `metadata.classes` sums to 79, while the committed
`bench/results/summary.json` carries classes 25/25/25 from the 75-query record. `bench/audit_queries.py` derives
its class list the same way and prints one line per class, including the four appended ones;
run it from the repository root:

```bash
python3 bench/audit_queries.py
```

**Abstention scores 0.0 on every arm.** The harness has no abstention notion: its metrics
(`recall@k`, `mrr@k`, `ndcg@k`) all ask "was a judged target retrieved?", and every metric
returns `0.0` when `relevant_ids` is empty. The abstention query is therefore a measured row that
scores **0.0 on every arm** and every metric — it lowers every arm's mean by the same amount, so
it is neither a quality gain for any arm nor excluded as a miss. It is a fixture for a future
abstention metric, not a quality statement.

## Request budget: the bench must not throttle its own owner

A full run fires several hundred HTTP calls at one shared endpoint. The remote side enforces a
rate limit per API key that is **shared with everything else the account is doing** and answers
`429 Too Many Requests` when it is exceeded. So repeated A/B runs used to throttle the owner's own
work, and the runs kept going, producing degraded rows that look like measurements.

The bench therefore paces remote calls with a token bucket, on by default:

| Knob | Value | Meaning |
| :--- | :--- | :--- |
| `--rpm` | flag | remote HTTP requests per minute |
| `NAN_BENCH_RPM` | environment | same, when the flag is absent; the flag wins |
| — | **10** | the default, used when neither is given |
| `--max-minutes` | flag | budget window for the run's expected duration |
| `NAN_BENCH_MAX_MINUTES` | environment | same, when the flag is absent; the flag wins |
| — | **45** | the default window |
| `--allow-long-run` | flag | required to start when the estimate exceeds the window |
| `--dry-run` | flag | print the plan and exit without sending anything |
| `--continue-on-throttle` | flag | keep going after a `429` instead of aborting (the run stays non-evidence) |

The documented cap is 60 requests/minute. The default is **10** — a sixth of it — because this
machine shares the account with a human: a run that takes the whole budget is a benchmark that stops
the owner from working.

**Why 10 and not 20.** The default **was lowered from 20 after a real run throttled at 20 rpm**: a
601-request plan, paced at 20, still collected `23 x 429` across three arms, because the rest of the
account was using the same key at the time. A rate that only looks safe is what produced that
incident, so the run now takes the slow lane and leaves ~50 requests/minute to the human. The cost is
wall clock: a 75-query, four-arm run (~300 remote calls) takes ~30 minutes at 10 rpm instead of ~15.

`--rpm 0` disables pacing and is the only explicit way to do it; an empty or mistyped variable never
silently turns the budget off.

**Loopback endpoints are never paced.** Detection is by URL host only — `localhost`, `*.localhost`
and any loopback address (`127.0.0.0/8`, `::1`) — never by a product name and never by DNS. A local
server has no shared budget, and delaying it would distort the latency this harness measures. That is
what keeps the local-embeddings arm honest while its rerank calls are still paced.

**The first `429` ends the run.** A budget that counts violations while continuing to commit them is
not respect for a shared budget, so the default is to stop:

1. the request that was refused is counted per arm and per capability (`embed` / `rerank`);
2. every later request raises `RequestThrottled` **before it is built**, so nothing more is sent;
3. the run writes `results/scratch.*` — including the throttle report and `aborted` (reason,
   `queries_completed`, `queries_attempted`, `queries_total`) — prints a short explanation, and exits
   with its own code **3**, never `0`.

The bench also does not retry a `429`: the retry spends more of the budget the remote just refused and
it hides the throttle from the count. The count is surfaced in three places:

- the printed summary, as a `throttle: 1 x 429 (semantic rerank=1)` line;
- the JSON artifacts, under `throttling` (`rpm`, `total`, `continued` and the per-arm counts);
- the A/B table, as a `429 responses` row, always printed so a column of zeros is a statement too.

Continuing past a throttle is opt-in with `--continue-on-throttle`, for the rare case someone
knowingly wants the rest of the pass. Even then the run is not a measurement: it writes
`results/scratch.*` only, marks `throttling.continued: true`, and still exits **3**.

A throttled run never overwrites the committed `latest.*` or `ab.*` evidence, and
`bench/aggregate_runs.py` refuses to fold one into a distribution because its rows are degraded, not
measured: `--force` folds it in anyway and the warning stays in the output.

### Know the cost before it is spent

Rerank stays remote, and the reranker is **one call per query**, so the rerank count is the number
that decides whether a run fits the shared budget. The bench measures its own cost from its arms — no
hand arithmetic:

- every run prints one estimate line at start-up, before the first call:
  `estimate: 376 requests (226 embed + 150 rerank), 376 paced -> ~37.6 min at 10 rpm`;
- the artifacts carry the observed cost per arm and per capability, in the JSON (`requests.arms`) and
  as `embed requests` / `rerank requests` rows in the embedding-endpoint A/B table;
- the `.md` report states the observed cost next to the plan.

The per-arm counts are an upper bound: a semantic arm embeds the whole pool once plus one query per
call, while the LEGO arms rebuild their candidate pool per query, so their doc embedding is charged
per query. A cache hit makes the observed count lower than the plan, never higher.

**Plan before spending:**

```bash
python3 bench/run_benchmark.py --dry-run
```

`--dry-run` prints the resolved arms, each arm's endpoint **host only** (never a path, never a
credential), the per-arm request counts, the estimate and the budget window, then exits `0` having
sent no request and written no artifact. That is what someone uses to decide *when* to run.

If the estimate exceeds the window (`--max-minutes` / `NAN_BENCH_MAX_MINUTES`, default **45**), the
run refuses to start and asks for `--allow-long-run`. Nothing is spent before that decision. At the
default 10 rpm the arithmetic is: a two-arm A/B `semantic,semantic-b` (~226 paced calls) fits
(~23 min), while the full six-arm ablation (~601 paced calls) estimates ~60 minutes and therefore
states its intent with `--allow-long-run` — which is what a one-hour run should require.

The policy — why a benchmark must not be a denial of service, and what makes a run publishable — is
written up in the local (untracked) `docs/benchmark.md`.

## Two embedding endpoints in one run

A local-versus-remote embeddings decision needs both arms over the **same queries, the same candidate
pool and the same session**; two separate runs diffed by hand cannot guarantee any of that. Declare a
second endpoint and the run builds `semantic-b` next to `semantic`:

```bash
export NAN_API_KEY="$(security find-generic-password -s NAN_KEY -w)"   # the reranker stays here
python3 bench/run_benchmark.py \
    --embed-base-url-b http://127.0.0.1:8000/v1 \
    --embed-model-b qwen3-embedding
```

Both arms embed against their own endpoint and **share the rerank endpoint**, so the embeddings are the
only variable. The flags fall back to the environment, which reuses the provider's own vocabulary with a
`_B` suffix:

| Flag | Variable | Meaning |
| :--- | :--- | :--- |
| `--embed-base-url-b` | `NAN_EMBED_BASE_URL_B` | second embeddings endpoint. Without it (flag or variable) no second arm is run and the benchmark behaves exactly as before |
| `--embed-model-b` | `NAN_EMBED_MODEL_B` | embeddings model for that endpoint |
| — | `NAN_EMBED_API_KEY_B` | credential for that endpoint; falls back to the embed key the first arm already resolved |

These variables are read by the benchmark only. The provider resolves `NAN_EMBED_BASE_URL` /
`NAN_EMBED_MODEL` and never looks at the `_B` ones, so an ordinary run is untouched.

The run gains an **Embedding endpoint A/B** table: the same quality metrics as the summary table, plus
mean/p50/p95 latency per arm and each arm's endpoint, model and cache identity. Rows are the harness's
own metric functions and the percentiles come from the same per-query records — the table adds the mean
latency, not a second measurement. The A/B run writes `results/ab.md`, `results/ab-summary.json` and
`results/ab.json`, and leaves the committed `latest.*` evidence alone.

The embedding cache keys on the endpoint that produces the vectors, so one arm can never answer with the
other's embeddings. `--fusion keyword` replaces both providers with the keyword one, leaving nothing to
compare, and the run says so rather than printing an empty table.

## Per-query records: the data a paired test needs

The **full** report — `results/latest.json`, and the `ab.json` / `scratch.json` variants — carries a
`per_query` section: one record per (arm, query), in the order the run produced them.

```json
{
  "arm": "semantic",
  "query": "How to configure the NAN_API_KEY?",
  "class": "lexical",
  "relevant": [12, 34],
  "retrieved": [12, 7, 34, 90],
  "latency_ms": 4021.7,
  "error": null
}
```

`retrieved` is the ranking itself, in rank order, truncated at the run's `top_k`; `relevant` is that
query's ground truth. Together they are enough to recompute `recall@k`, `mrr@k` or `ndcg@k` for every
`k` up to `top_k`, and to compare two arms query by query — which queries improved, which regressed —
**after** the run, without spending the budget a second time. Aggregates cannot be un-aggregated, which
is why the records exist. Document contents are deliberately not repeated: `corpus.jsonl` holds them and
the ids are the join key, so the section stays small.

An arm that raised keeps its record, with `error` set and `retrieved` empty: a failed query is a result,
and silently dropping it would leave a clean-looking run that never happened. Those records are the ones
the arm aggregates already exclude.

`summary.json` contains no `per_query` and no `pooling_report` (`per_query` and `pooling_report` are
filtered out before it is written), so the committable artifact stays small and a clean run's
`summary.json` is byte for byte what it was before this section existed. The section is data only: the
harness reports rankings, it does not run the paired test — `paired_eval.py` does, below.

## Offline paired evaluation: what the recorded pools can answer

`bench/paired_eval.py` is the paired test those records were made for, and it runs offline: no
provider, no network, no new candidate. Every number it prints is computed from one artifact.

```bash
python3 bench/paired_eval.py --artifact bench/results/scratch.json          # Markdown on stdout
python3 bench/paired_eval.py --artifact bench/results/scratch.json --dry-run # plan only, nothing scored
python3 bench/paired_eval.py --artifact bench/results/scratch.json \
    --format json --out /tmp/paired                                          # paired_eval.json + .md
```

It reads `per_query`, rebuilds each query's candidate pool as the union of the recorded rankings, and
replays that pool through one named fusion strategy:

| strategy | fusion it builds | what it replays |
| :--- | :--- | :--- |
| `weighted` (default baseline) | `WeightedFusion()` | the shipped weights, 0.2 / 0.5 / 0.3 |
| `rrf` | `RRFFusion()` | rank fusion, `k=60` |
| `gated` | `GatedFusion(RRFFusion())` | the recipe `--fusion gated` runs |
| `convex` | `ConvexFusion()` | min-max normalised weighted sum |
| `logodds` | `LogOddsFusion()` | logistic-normalised weighted sum |
| `keyword` | `KeywordOnlyFusion()` | the keyword arm's own order |

The fusions are imported, never re-implemented: a replay builds the same objects `run_benchmark.py`
builds, and it reuses the harness's metric table and paired bootstrap, so an offline delta and a
published one are the same statistic.

**What the signals are.** `SmartRetrieval` fuses three per-candidate signals and a recorded arm replays
one of them, so an artifact may carry the `keyword` and the `semantic` arm and nothing else — an arm
outside those two (`engram`, `semantic-b`) is refused rather than guessed into a slot it never filled.
`retrieved` is a ranking, not a score, so a document's signal is its rank score `(n - rank + 1) / n`,
with `0.0` for a pool document that arm did not rank. A record may instead carry an optional `scores`
object covering exactly the ids it retrieved; those values are then used verbatim. No record carries a
rerank score, so the rerank slot is `0.0` for every candidate: that weight is multiplied by zero and
cannot change an order.

**What the report contains.** Per strategy, the six quality metrics over the replayed queries; and per
strategy, a paired bootstrap of `(strategy - baseline)` at 95 %, `--seed 42` and `--iterations 10000`
(the published defaults), so a delta is a paired statement about *these* queries with the
query-sampling noise attached. A query missing one of the two vectors — an arm that raised, an empty
ranking — is excluded **and counted** in `queries.excluded`; it is never averaged in as a zero.

**Output is deterministic and never touches published evidence.** No clock is read and the JSON is
sorted, so the same command on the same artifact produces the same bytes; the report goes to stdout or
into `--out`, and `latest.*` is never written.

**What a replay proves.** That one fusion orders the *recorded* candidates better than another, by a
delta you can compare with the run-to-run spread of §8.7 in the local (untracked) `docs/benchmark.md`.

**What it cannot prove.** Nothing about candidate generation (the pool is whatever the run already
retrieved, so no recall change can be attributed to a candidate-stage change), nothing about live
latency (no request is sent), and nothing about a fresh run: the run-to-run spread is a re-execution
property and this tool does not re-execute. Two degenerate comparisons follow from the reconstruction
and are worth knowing before reading a table. Over rank-derived signals that span `[0, 1]` with a `0.0`
floor, `convex` is the identity and matches `weighted` exactly; and the gate in `gated` sees a
saturated keyword signal (top score `1.0`, large margin), answers "keyword is conclusive" and
reproduces the keyword arm. Neither is evidence about `ConvexFusion` or `GatedFusion` on real score
scales — only about what a ranking-only artifact can distinguish.

Exit codes: `0` report produced, `2` refused (malformed artifact, unknown strategy, baseline not among
the replayed strategies). `--dry-run` validates the artifact, prints the
`queries=/excluded=/top_k=/strategies=/seed=` plan and exits `0` without scoring or writing anything.

Its tests are part of the repository's `testpaths` (`pyproject.toml:57` covers `tests`, `tools` and `bench`), and can also be run explicitly:

```bash
.venv/bin/python -m pytest bench/test_paired_eval.py
```

## Long-horizon conversational memory evaluation

`bench/memory_eval.py` is our own deterministic, offline, stdlib-only long-horizon conversational
memory scenario, inspired by LongMemEval (S17) — it is **not** LongMemEval: no external dataset,
no dependency, and no comparative percentage claim against LongMemEval, LoCoMo or any other
benchmark (S18). Six sessions over 2026-01-06..2026-06-30, 22 documents, 4 queries: four language
fact chains whose obsolete ends are superseded by migrated ones, plus contradiction, duplicate,
complementary and unknown pairs — the five verdicts of the closed vocabulary.

```bash
env -u NAN_API_KEY python3 bench/memory_eval.py            # JSON on stdout
env -u NAN_API_KEY python3 bench/memory_eval.py --seed 7 --top-k 5
env -u NAN_API_KEY python3 bench/memory_eval.py --out /tmp/memory_eval.json
```

It measures through the existing components only: retrieval ordering via `SmartRetrieval` +
`KeywordProvider` (the offline keyword path; the pool rows carry the same `_temporal` projection
real `EngramSource` candidates carry, so the evaluated path ranks rows exactly the way the
production keyword path does), contradiction/invalidation via `contradiction.decide`
+ `invalidations_from_decisions` + `resolve_invalidations`, supersede edges via
`memory_graph.MemoryGraph`, temporal relevance via `memory.MemoryFactors` with a pinned injected
clock, and the `smart_search` scope filter. The JSON carries `current_fact_hit@k`,
`obsolete_recovered@k` (lower is better), `conflict_resolved`, `missed`, `tokens_consumed` (the
documented stdlib whitespace-split estimate, imported from `run_benchmark`), p50/p95 latency and
the corpus/session counts. The scenario is seeded (`--seed`, default 42): the same seed rebuilds
the same documents, queries and expected verdicts; only the latency is a machine measurement. The
measured numbers of the 2026-12-16 run live in §12 of the local (untracked) `docs/benchmark.md`,
and the measured before/after of the T22 obsolete-recovery ordering fix (§12's
`obsolete_recovered@1 = 1.0` failure) in §14.

**Ability slices and abstention (T27/T30).** The JSON also carries `ability_slices`, a
LongMemEval-shaped reporting view of the same structures (Wu et al., ICLR 2025, `arXiv:2410.10813`
— the five abilities; `documented`): `information_extraction`, `multi_session_reasoning`,
`temporal_reasoning`, `knowledge_update` and `abstention`. The scenario stays our own — not
LongMemEval, no dataset, no comparative percentage claim (S18) — and nothing in `metrics` changes.
The abstention slice measures T30's keyword-path rule: the keyword branch returns an empty ranking
when no candidate shares a query token with the question (scored-candidates-only; unscored pools
unchanged), so `strict_empty_ranking_rate` went 0.0 → 1.0 over 6 abstention queries while the
pinned metrics stayed put. Measured numbers live in §18 of the local record.

**Brain-memory wave slices (T31–T39).** The JSON also carries top-level slice keys —
`calibration`, `prospective`, `procedural`, `retention`, `activation`, `schema`, `transactive`
and `executive` — each an own-deterministic-scenario metric of the shipped brain-memory module
(`src/metamemory.py`, `src/memory_prospective.py`, `src/memory_procedural.py`,
`src/memory_retention.py`, `src/memory_activation.py`, `src/memory_schema.py`,
`src/memory_transactive.py`, and the executive working-memory ops + source-monitoring
provenance query), never a quality claim and never a cross-benchmark comparison (S18); the
pinned `metrics` keys and values are unchanged. The affective salience/valence slice (T31)
lives in `bench/reflection_eval.py`. Measured numbers live in §20–§21 of the local record.

## Dreaming/reflection pass evaluation

`bench/reflection_eval.py` is the measured evidence for the observational reflection/dreaming pass
(T10, audit S13/S17): a deterministic, offline, stdlib-only scenario — a seeded multi-session
timeline over the seven resolution families (`new`, `duplicate`, `complementary`, `temporal_change`,
`contradiction`, `unknown`/flagged, `stale`) driven through `memory_reflection.reflect` with its
default extractor at a pinned instant, and through `MemoryManager` + `LongTermMemoryAdapter` (in a
system temp directory the run removes) where persistence and idempotency are proven. No external
dataset, no network, no API key, no dependency, and no comparative percentage claim (S18).

```bash
env -u NAN_API_KEY python3 bench/reflection_eval.py            # JSON on stdout
env -u NAN_API_KEY python3 bench/reflection_eval.py --seed 7
env -u NAN_API_KEY python3 bench/reflection_eval.py --out /tmp/reflection_eval.json
```

It measures through the existing components only: resolution via `memory_reflection.reflect` (the
shipped contradiction rules plus the temporal information), persistence and idempotency via
`MemoryManager` + `LongTermMemoryAdapter` with a durable read-back through a fresh adapter on the
same path, and the `tokens_consumed` estimate imported from `run_benchmark`. The JSON carries
`resolution_accuracy` per family, `idempotent` (a second pass over the same episodes adds zero
promotions/merges/supersessions; already-recorded episodes are skipped as `already-reflected`),
`deterministic_repeat` (a third pass reproduces the second exactly), `provenance_retention_rate`
(derived records carry their originating episode ids, also in the durable store's tags),
`history_retention_rate` (a superseded record's window closes and it is kept — nothing is deleted),
`unknown_flag_rate`, `tokens_consumed`, p50/p95 latency and the counts. The scenario is seeded
(`--seed`, default 42): the same seed rebuilds the same episodes and expected outcomes — the
lexical patterns the contradiction rules read are name-independent, so a seed changes names and
values, never verdicts; only the latency is a machine measurement. The measured numbers of the
2026-12-16 run live in §13 of the local (untracked) `docs/benchmark.md`. The 2026-12-17 wave added
an affective slice (T31): seeded nonzero salience/valence metadata carried through the lifecycle,
13/13 checks, accuracy 1.0, with the prior reflection metrics identical
(§20 of the local record).

## Self-improvement instruments

Four offline, stdlib-only, seeded instruments (self-improvement wave, audit S19/S20) — measured
numbers in §15–§19 of the local (untracked) `docs/benchmark.md`:

### Metamorphic relation suite

`bench/metamorphic_eval.py` (T24) checks the shipped retrieval path against metamorphic relations
instead of fixed expected outputs: MR-1 irrelevant-doc invariance, MR-2 scope monotonicity, MR-3
`tokens_used` monotonicity (Option A — the skip-continue packing included-set counterexample, budget
15 → `[C]`/7 tokens vs 16 → `[A]`/16 tokens, is a documented boundary, not a failure), MR-4
corpus-order invariance, MR-5 supersession (invalidated scored 0.0, below current), MR-6 weaker
duplicate-invariance + `build_context` duplicate drop.

```bash
env -u NAN_API_KEY python3 bench/metamorphic_eval.py            # JSON on stdout; exit 0 only when all relations pass
```

Pass/fail on the healthy path only: it proves the relations hold, not that the checks fire on
faults (§19) and not that tests kill mutants (§16).

### Seeded AST mutation check

`bench/mutation_check.py` (T25) generates seeded mutants of a module by stdlib AST rewriting, runs
its test target, and reports killed/survived counts, a mutation score with a Wilson 95% interval,
stable mutant ids and a survivor backlog. Deterministic per `--seed` (default 42).

```bash
env -u NAN_API_KEY python3 bench/mutation_check.py \
    --module src/context_builder.py --test-target tests/test_context_builder.py
env -u NAN_API_KEY python3 bench/mutation_check.py \
    --module src/candidate_store.py --test-target tests/test_candidate_store.py
```

A mutation score is not a real-fault rate (Just et al., FSE 2014; Papadakis et al., ISSTA 2018 —
`documented`); the survivor backlog is the recorded improvement input, never noise to hide.

**Harness invariant (fixed in `212dd24`, local record §28.2).** `cmp_flip` /
`membership_flip` index only flippable ops, and `generate_candidates` skips any
mutant whose unparse equals the original (defensive invariant) — before the fix,
no-op candidates (4/22 generated for `context_builder`, 17/88 for
`candidate_store`) inflated the survivor backlog. Re-measured exact (seed 42,
max-mutants 12) at HEAD `40bf988`: `context_builder` 12/12 = **1.0** (Wilson95
[0.7575, 1.0], no survivors); `candidate_store` 11/12 = **0.917** (Wilson95
[0.6461, 0.9851]), the single survivor `251:41` (cmp_flip, `top_k <= 0` → `<` in
`_search_list`) a **documented genuine equivalent mutant** — both forms return
`[]` for 0, negative and `None`. A harness allowlist for known-equivalent
mutants is an optional future step (not done).

### Paired statistical comparison

`bench/stats_compare.py` (T26) compares two paired vectors of per-query metric values (same order,
e.g. recall@5 of version A vs version B) with a stdlib paired bootstrap CI, a two-sided permutation
test and a verdict. Deterministic per `--seed`; identical vectors report p exactly 1 and
`inconclusive`; malformed input raises before any resampling.

```bash
python3 bench/stats_compare.py --a results/a.json --b results/b.json
python3 bench/stats_compare.py --a '[0.5, 0.4]' --b '[0.7, 0.6]' --seed 42
cat a.json | python3 bench/stats_compare.py --a - --b b.json
```

A paired comparison for gating decisions — not an absolute quality claim, not a cross-corpus
statement (paired bootstrap vocabulary: Dror et al., ACL 2018; Koehn 2004 — `documented`).

### Defect-seeded regression bank

`bench/defect_bank.py` (T28) applies the seeded-defect method (Boehm & Port 2002 — `documented`):
each of ten entries injects one named, minimal deviation of a real shipped behaviour (a module
attribute patched inside `try/finally`, or a faulty callable handed to the same check) and proves
the check passes on the healthy component and fails on the faulted one.

```bash
env -u NAN_API_KEY python3 bench/defect_bank.py            # JSON on stdout; detection_rate
```

The detection rate is over self-seeded faults: it proves the checks fire on THESE faults, not fault
space coverage — the mutation instrument above is the complementary measure.

## Product-scale scale benches: the scaling curve and the exact keyword index (P3/P3b)

Two offline, seeded instruments back the product-scale wave's scale verdict
(`docs/benchmark.md` §27, `design/audit-integration.md` §5.10):

- `bench/scaling_bench.py` measures the shipped exhaustive keyword scan
  (full-corpus candidate build + ranking, exactly as the harness scores it).
  The recorded P3 envelope (seed 42, 20 queries, top_k 10): p50/p95 ms at
  500 docs 3.62/4.32; 2 000 14.05/16.28; 8 000 59.72/94.75; 16 000
  126.80/182.42; 32 000 261.54/370.79; 64 000 507.55/636.46 — linear
  (128× corpus → 140× p50, 147× p95). p95 crosses 200 ms between 16 000 and
  32 000 and 500 ms between 32 000 and 64 000; the ≳50 000 clause is met at
  64 000. That triggered the index reopen clause: a specialized index is
  justified, not deferred.

- `bench/keyword_index_bench.py` measures `src/keyword_index.py` — the exact
  inverted index over the keyword scoring path — against the exhaustive scan,
  per corpus size:

```bash
env -u NAN_API_KEY .venv/bin/python bench/keyword_index_bench.py \
    --sizes 500,2000,8000,16000,32000,64000          # the recorded run (seed 42)
env -u NAN_API_KEY .venv/bin/python bench/keyword_index_bench.py --sizes 500,2000,8000 --queries 10
env -u NAN_API_KEY .venv/bin/python bench/keyword_index_bench.py --seed 7 --top-k 10 --out /tmp/ki.json
```

**Guarantees.** The index's scores are exactly the shipped `keyword_score`
(bench tokenizer and stopwords reproduced verbatim and pinned equal), so
correctness is an exact top-k id equality against the exhaustive reference —
measured **true at all six sizes** in the recorded run. Deterministic per
`--seed` (default 42): the seed makes the inputs repeatable, not the clock;
latency is a machine measurement. Index build time is reported separately
(`build_ms`) and never mixed into per-query latency.

**Caveats — read before quoting a speedup.**

- The two arms are not symmetric by design: the exhaustive arm times the whole
  per-query retrieval (candidate build + ranking, as `scaling_bench.py` does);
  the index arm times `KeywordIndex.search` only — the eliminated candidate
  build is the index's win.
- Speedup on the synthetic dense vocabulary, after the top-k partial-selection
  optimization (`5009b81`, local record §28.1): p50 speedup 60.5x at 500 docs,
  up to 81.6x at 8 000 and 65.8x at 64 000; the p95 speedup still shrinks at
  64 000 (5.2x) because of the residual GC pause below.
- **16 000-doc p95 anomaly — eliminated (`5009b81`, local record §28.1):** the
  full hit-set sort that produced it is replaced by a top-k partial selection
  (threshold min-heap + `heapq.nsmallest`, position tie-break reproducing
  stable-sort order exactly; full-sort path kept for `top_k=None` or
  `top_k >= len(hits)`). Index p95 at 16 000 is now 2.025 ms vs the exhaustive
  115.60 ms (speedup 57.1x p95); correctness exact at every size. **Residual,
  recorded honestly:** the 64 000 p95 (101.860 ms) is an intermittent
  GC/allocation pause in the long-running bench process, not algorithmic — a
  3-run reproduction measured one query at 105 ms in one run and all ≤ 7.7 ms
  in the other two (per-query cost ~6–8 ms, p50 7.0 ms).
- Tie-break divergence is documented, not a correctness failure: undated ties
  break by stringified id asc in the index (insertion-order independent) vs
  arrival order in the shipped keyword branch.
- The index is **opt-in** (`src/keyword_index.py`): no persistence — it is
  derived RNA, rebuildable from the corpus. It is now **wired behind the
  explicit opt-in flag** (`de8b26a`): `SmartRetrieval(keyword_index=True)` /
  `ContextRetrieval(keyword_index=True)`; default off leaves the shipped path
  byte-for-byte unchanged (local record §29).

**Retrieval-level arm (P7 integration, `de8b26a`).** With the flag wired, the
bench also measures the retrieval itself — the index flag off vs on through the
real retriever (`retrieval_level` in the report; `--sizes 2000,8000,16000`,
seed 42, 20 queries, top_k 10):

- Two timing views per arm: **ranking only** (the stage the index replaces) and
  **retrieval** (the whole per-query keyword retrieval — shared full-corpus
  candidate build + ranking, exactly as `scaling_bench.py` does).
- **Equality check:** the on/off arms must produce identical results —
  correctness/equality measured **true over all 20 queries at every size**.
- The one-time pool index build is reported as **`warmup_ms`** (27.2 / 102.5 /
  224.1 ms at 2 000 / 8 000 / 16 000) and never mixed into per-query latency.
- The timed loop **disables cyclic GC** (`gc.disable()` around the measurement,
  re-enabled in `finally`) — documented, consistent with the §28.1 GC-pause
  caveat.
- Recorded figures: ranking speedup 2.20x/1.97x, 2.36x/2.10x, 2.29x/2.58x
  (p50/p95) at 2 000 / 8 000 / 16 000 docs; retrieval arm 13.95/16.45 →
  12.74/16.08, 55.05/60.15 → 47.76/51.74, 115.61/133.03 → 100.29/147.44 ms
  p50/p95.
- **Limits:** the end-to-end speedup is diluted (~1.1x) by the shared candidate
  build the index does not replace inside `smart_search`; the 16 000 retrieval
  p95 (0.90x) is run-to-run noise on the shared-build arm; ranking p95 is
  consistently 2.1–2.6x (local record §29).

## Structure

- `run_benchmark.py`: The main benchmark runner.
- `memory_eval.py`: The own LongMemEval-inspired long-horizon conversational memory evaluation —
  deterministic, offline, stdlib only; no external dataset, no dependency, no comparative
  percentage claims (S17/S18); carries the `ability_slices` view and the abstention metrics
  (T27/T30), plus the brain-memory wave slice keys — `calibration`, `prospective`, `procedural`,
  `retention`, `activation`, `schema`, `transactive`, `executive` (T31–T39).
- `reflection_eval.py`: The measured evidence for the observational reflection/dreaming pass —
  deterministic, offline, stdlib only; resolution families driven through `memory_reflection.reflect`,
  persistence/idempotency through `MemoryManager`; no external dataset, no dependency, no comparative
  percentage claims (S13/S17/S18); carries the affective salience/valence slice (T31).
- `metamorphic_eval.py`: The offline metamorphic relation suite (T24) — MR-1..MR-6 over retrieval,
  budget, scope and supersession; pass/fail on the healthy path, no provider, no network.
- `mutation_check.py`: The seeded stdlib AST mutation check (T25) — mutation score with Wilson 95%
  interval and survivor backlog per module/test-target pair.
- `stats_compare.py`: The stdlib paired bootstrap CI + two-sided permutation comparison (T26) for
  paired per-query metric vectors, with a verdict.
- `defect_bank.py`: The defect-seeded regression bank (T28) — ten seeded retrieval/memory faults,
  each proven detected by the same invariant check on the healthy and the faulted implementation.
- `paired_eval.py`: The offline paired evaluator — replays recorded rankings through a named fusion and
  reports paired bootstrap deltas. No provider, no network, no new candidate.
- `engram_engine.py`: A standalone SQLite FTS5 replica of Engram's engine.
- `scaling_bench.py`: The linear-scan scaling measurement — exhaustive keyword
  scan p50/p95 per corpus size; the reopen-condition evidence for the vector
  index seam (P3 record: `docs/benchmark.md` §27.3).
- `keyword_index_bench.py`: The exact keyword index bench (P3b) — exhaustive
  scan vs `src/keyword_index.py` per size: p50/p95 both arms, build time,
  speedup, and exact top-k correctness against the exhaustive reference
  (record: `docs/benchmark.md` §27.4, top-k optimization §28.1, opt-in
  integration §29; caveats incl. the eliminated 16 000-doc p95 anomaly, the
  64 000 GC-pause residual and the retrieval-level arm above).
- `corpus.jsonl`: The benchmark corpus.
- `queries.jsonl`: The benchmark queries with ground truth.
- `results/`: Directory containing the latest benchmark reports in JSON and Markdown.
  An A/B run writes `ab.md`, `ab-summary.json` and the git-ignored `ab.json` instead of overwriting them.
  The full `*.json` reports carry the per-query records; `*-summary.json` never do.
- `test_bench.py`, `test_paired_eval.py`, `test_memory_eval.py`, `test_reflection_eval.py`,
  `test_metamorphic_eval.py`, `test_mutation_check.py`, `test_stats_compare.py`,
  `test_defect_bank.py`: The bench's own tests (see above; part of `testpaths`, and also runnable
  explicitly).
