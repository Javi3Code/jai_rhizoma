# Judged evaluation oracle and paired measurement plan

> **Preparation only.** No bench command has been run for this feature, no
> measurement has been performed, and no quality claim is made. This document
> defines the judged oracle contract and the paired measurement plan to execute
> only after explicit authorization.

## Judged oracle (`bench/judged_scenarios.jsonl`)

One JSON object per line, keys:

| Key | Rule |
| :--- | :--- |
| `id` | non-empty string, unique, prefixed `judged-`; disjoint from published corpus ids |
| `query` | non-empty query string |
| `class` | one of `duplicate`, `temporal`, `contradiction`, `abstention` |
| `expected.relevant_ids` | list of non-empty strings; empty only for `abstention` |
| `expected.abstain` | boolean; `true` only for `abstention` |
| `rationale` | non-empty justification for the judged outcome |
| `status` | `judged` or `needs_judgement` |

`duplicate`, `temporal` and `contradiction` must have non-empty
`expected.relevant_ids` and `expected.abstain: false`; `abstention` must have
empty `expected.relevant_ids` and `expected.abstain: true`.

**Seeded from the published 79-query file.** The four judged scenarios already
present in `bench/queries.jsonl` are copied verbatim in query text, rationale
and expected outcome (ids rendered as strings per schema), with only the class
spelling normalised to the oracle vocabulary: `duplicadas` → `duplicate`,
`temporal` → `temporal`, `contradictorias` → `contradiction`, `abstention` →
`abstention`.

**New entries.** `judged-abstention-nan-retries` is a second abstention derived
from fixture evidence: docs 36 and 61 mention fallback and rate limits, but no
corpus document states a retry count for `NaNProvider`. `judged-duplicate-semantic-near`
is marked `needs_judgement`: docs 37 and 56 both discuss semantic retrieval
benefits, but the fixture does not state that they are duplicates, so it is kept
for human judgement and excluded from scoring. No relevance fact is invented.

## Scorer (`bench/judged_oracle.py`)

Stdlib-only, no network, no dependency, no persistence, no clock.

- `load_scenarios(path=None)` returns validated records in file order. Malformed
  JSON, missing/unexpected keys, wrong types, invalid classes/statuses,
  inconsistent expected outcomes and duplicate ids raise `ValueError` with the
  line and reason.
- `score(scenario, retrieved_ids)` returns a deterministic dict with `id`,
  `precision`, `recall`, `abstention_correct`, `abstain_expected` and
  `abstain_predicted`. Retrieved ids are de-duplicated in order and compared as
  strings.
- Only `status: judged` scenarios may be scored; scoring a `needs_judgement`
  record raises `ValueError`.

Conventions pinned by `tests/test_judged_oracle.py`:

- For scenarios with non-empty `relevant_ids`: `precision = hits / len(retrieved)`
  (`0.0` when nothing was retrieved) and `recall = hits / len(relevant)`.
- For `abstention` (empty `relevant_ids`): `precision = 0.0` and `recall = 0.0`;
  the abstention signal is `abstention_correct`.
- `abstain_predicted` is `true` when `retrieved_ids` is empty; `abstention_correct`
  is `abstain_predicted == expected.abstain`.

## Paired measurement plan (baseline vs candidate)

Once a run is authorized, compare **baseline** and **candidate** on the same
oracle scenarios, in the same order, using `bench/stats_compare.py` (stdlib
paired bootstrap CI + two-sided permutation test; deterministic per `--seed`).

### Metrics

Build one paired vector per metric over the scenarios that are `status: judged`
(`needs_judgement` is always excluded):

1. **Graded relevance** — per-scenario `recall` from
   `judged_oracle.score`, in scenario order; a second vector with per-scenario
   `precision` is reported alongside it.
2. **Abstention accuracy** — per-scenario `abstention_correct` encoded as `1.0`
   for `true` and `0.0` for `false`, in the same scenario order.

Compare the baseline vector and the candidate vector of the same metric with
`bench/stats_compare.py`:

```bash
python3 bench/stats_compare.py --a baseline_recall.json --b candidate_recall.json --seed 42
python3 bench/stats_compare.py --a baseline_abstention.json --b candidate_abstention.json --seed 42
```

`--a` is the baseline vector, `--b` the candidate vector (deltas are `b - a`);
each accepts a JSON array file, a literal JSON array or `-` for stdin. Defaults
are `--resamples 10000`, `--alpha 0.05`, `--seed 42`.

### 3-run median rule

Run each arm three times under the same declared settings and record all three
runs (never only the best one). For each scenario and metric, take the **median
of the three runs** as that arm's paired value; the resulting baseline and
candidate median vectors are what `stats_compare.py` compares. This reduces the
effect of a single noisy run without inventing a number across different queries.

### Decision rule

Use the stats_compare verdict, not the point difference alone:

- declare the candidate **better** on a metric only when the 95% paired-bootstrap
  CI of `mean(candidate - baseline)` lies entirely above `0` (`verdict:
  b_better`) **and** the median difference exceeds the observed run-to-run range
  of the three runs;
- `a_better` means the candidate is worse;
- `inconclusive` (including a CI that straddles `0` or identical vectors) means
  **no quality claim** for that metric.

Never quote a point difference from one run as a gain.

### Honest caveats

- **Small n.** There are currently 5 `judged` scenarios (plus 1
  `needs_judgement` excluded). Bootstrap and permutation intervals at this size
  are wide and low-power; a small p-value alone is not evidence of general
  quality.
- **Discrete metrics.** Precision/recall and binary abstention correctness take
  few values; abstention accuracy rests on 2 scenarios, so one flip moves it by
  0.5.
- **Not a sample.** These scenarios are hand-judged fixtures, not a random
  sample of user queries. Results describe only these scenarios and cannot be
  generalised to the corpus or to production.
- **Oracle coverage still open.** `needs_judgement` records are excluded until a
  human judges them; the set is preparation for a measurement, not a finished
  oracle.
- **Paired, not absolute.** `stats_compare.py` speaks only about the paired
  difference on the same queries; it is not an absolute quality score, not a
  cross-corpus statement, and not a latency measurement.
- **No measured result yet.** No bench command has been run, no artifact in
  `bench/results/` was produced by this feature, and nothing here changes or
  overwrites the published numbers.

## Guard: do not overwrite the published 75-query record

Facts pinned at the base tree (`44dfaa4`):

- `bench/queries.jsonl` holds **79** queries: the original 75 (25 `lexical`, 25
  `paraphrase`, 25 `conceptual`) plus the four appended judged scenario queries
  (`duplicadas`, `temporal`, `contradictorias`, `abstention`).
- `bench/results/summary.json` is the published **75-query** record (its
  `metadata.classes` is 25/25/25). It must not be overwritten by an exploratory
  run over the 79-query file.

Rule for running benches without touching that record:

1. Always pass `--arms <comma-separated subset>` (and/or `--offline`, or declare
   a second embedding endpoint for an A/B run). `run_benchmark.py` treats a run
   as publishing only for the unflagged full recipe; `--arms` (or `--offline`,
   a second endpoint, or a non-default `--rerank-depth`) makes
   `is_publishing_run` false.
2. With publishing off, `results_slug_for` writes only:
   - `bench/results/ab.*` when a real two-endpoint A/B comparison exists, or
   - `bench/results/scratch.*` for a subset, degraded or throttled run.
   It never writes `latest.*` or `summary.json`.
3. Run `--dry-run` first to see arms, request estimate and budget window before
   spending anything. Do not copy `ab.*` or `scratch.*` over `summary.json` /
   `latest.*`, and do not launch the unflagged full recipe until a deliberate
   re-baseline is authorized.
