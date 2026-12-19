# LTS-readiness validation — Rhizoma

Date of validation: 2026-12-18. Validation HEAD: `main` at `2ede01e`
(branch `feature/lts-validation`; this guide is added on top of the docs
re-baseline `92b2add` of the same feature). Every observed number below was
produced by a command run against that state; commands and their outputs are
cited in §7.

## 1. Purpose and scope

This is the tracked, durable record of the LTS-readiness validation sweep
(feature `lts-validation`, ODD task `odd/tasks/lts-validation.md`, specs S3+S4).
"LTS" here means: the repository is stable, reproducible and honestly
documented enough that its own authoritative validation gates can be re-run
offline at any time, with zero required dependencies, and the recorded evidence
matches the shipped code.

Scope caveats — every gate and every number in this record carries them:

- **Own-scenario.** Quality measurements (defect bank, metamorphic relations,
  memory eval, mutation checks, keyword-index bench) run on this repository's
  own scenario, not on any published corpus. A gate result here is not a
  recall/nDCG figure for the published corpus.
- **Stdlib-only.** `pyproject.toml` `[project] dependencies = []` stays; default
  paths import stdlib only. Gates are run with the repo venv or bare `python3`,
  offline, with no API key.
- **Offline.** No gate touches the network. The metamorphic, defect-bank and
  memory-eval gates are run with `env -u NAN_API_KEY` to prove they do not need
  a provider key.

## 2. LTS criteria

The validation asks whether the repository satisfies these numbered criteria:

1. **Reproducible offline verification suite.** The full pytest suite
   (`testpaths: tests, tools, bench`) passes with zero failures, offline.
2. **Zero required dependencies.** `dependencies = []` in `pyproject.toml`; the
   keyword fallback path works with no API key and no network.
3. **Deterministic inert-by-default modules.** New surfaces ship inert and
   opt-in, with loud validation of every write, documented contracts, and
   packaging pins (every `src/` module listed in `py-modules`).
4. **Evidence-backed claims.** No quality claim without a measured number from
   a bench run; labels `verified` / `documented` / `inferred` per
   `design/memory-architecture.md` Evidence discipline (S18: no comparative
   percentage claims).
5. **Documented repeatable validation procedure.** The gates and their expected
   results are recorded here (§4) so anyone can re-run the validation offline.

## 3. Gate table

All results below were observed by the parent during this sweep at `2ede01e`
(`[verified]` — parent run). In addition, the writer of this guide re-ran a
subset of quick gates at `92b2add` (docs-only on top of `2ede01e`) and observed
the same numbers; those rows are marked "re-confirmed by this guide" in
§7.

| Gate | Command | Observed result | Status |
| --- | --- | --- | --- |
| Full suite | `.venv/bin/python -m pytest` | `2627 passed, 197 subtests passed in 56.94s`, exit 0 | `[verified]` PASS |
| Packaging pins | `tests/test_packaging.py` | 24 tests pass; `dependencies = []`; every `src/` module in `py-modules` | `[verified]` PASS |
| Metamorphic relations | `env -u NAN_API_KEY .venv/bin/python bench/metamorphic_eval.py` | 6/6 relations passed | `[verified]` PASS |
| Defect bank | `env -u NAN_API_KEY .venv/bin/python bench/defect_bank.py` | seeded 10, detected 10, detection_rate 1.0 — over self-seeded faults, never beyond | `[verified]` PASS (caveat carried) |
| Mutation `context_builder` | `bench/mutation_check.py --module src/context_builder.py --test-target tests/test_context_builder.py` | killed 12/12, mutation_score 1.0, survivors [] | `[verified]` PASS |
| Mutation `candidate_store` | mutation check on `src/candidate_store.py` | killed 11/12, mutation_score 0.916667; survivor `251:41` is the documented genuine equivalent mutant; Wilson95 upper 0.985135 | `[verified]` PASS (one documented equivalent survivor) |
| Memory eval | `env -u NAN_API_KEY .venv/bin/python bench/memory_eval.py` | `abstention_rate` 1.0 (6/6 abstention correct); metric keys current_fact_hit/obsolete_recovered at 1/5/10, conflict_resolved, tokens, latency present | `[verified]` PASS |
| Corpus vs summary | `wc -l bench/queries.jsonl`; `bench/results/summary.json` | corpus 79 lines; `metadata.query_count` 79 — match | `[verified]` PASS |
| Rust crate | `cd gpui-memory-view && cargo test --offline` | 41 passed (14+11+6+9+1), 0 failed, 0 warnings | `[verified]` PASS |
| Installed extension sync | `python3 tools/settings/sync_installed_extension.py --check` | 6 OK | `[verified]` PASS |
| Offline e2e | `python3 tools/e2e/e2e_agentic.py --offline` | PASS (13/13 checks), exit 0 — oracle local-only (`tools/e2e` is git-ignored) | `[verified]` PASS (local-only oracle) |
| Product CLI | `PYTHONPATH=src python3 -m rhizoma_cli --help` | subcommand list (`search`, `context`, `export-view`, `backup`, `restore`, `cache`, `envelope`), documented exit codes 0/1/2, exit 0 | `[verified]` PASS |
| Keyword-index bench | `env -u NAN_API_KEY .venv/bin/python bench/keyword_index_bench.py --sizes 500,2000,8000` | `correctness: true`; observed index p50 speedup ~58.2x at the largest size; retrieval-level ranking speedup ~1.14x (p50) / ~1.09x (p95) | `[verified]` PASS — run-to-run observable; re-run to refresh |

Zero failures across all gates.

## 4. Repeatable validation procedure

Run, offline, no API key, no network, in this order:

1. `git rev-parse --short HEAD && git status --short` — know the candidate and
   do not mix concurrent work.
2. `.venv/bin/python -m pytest` — expect `2627 passed, 197 subtests`, zero
   failures. Compare the observed count with the number in `README.md`;
   re-baseline the README count when the suite changes; never edit the number to
   match an aspiration.
3. `env -u NAN_API_KEY .venv/bin/python bench/metamorphic_eval.py` — expect 6/6
   relations passed.
4. `env -u NAN_API_KEY .venv/bin/python bench/defect_bank.py` — expect 10/10
   detected, detection_rate 1.0 (self-seeded faults only).
5. `env -u NAN_API_KEY .venv/bin/python bench/mutation_check.py --module src/context_builder.py --test-target tests/test_context_builder.py`
   — expect 12/12 killed, mutation_score 1.0, no survivors.
6. The `candidate_store` mutation check pair — expect 11/12 killed, mutation
   score 0.916667, the single survivor `251:41` (documented genuine equivalent
   mutant: `top_k <= 0` → `<` in `_search_list`; both forms return `[]` for
   0/negative/None). The survivor backlog is improvement input, not noise.
7. `env -u NAN_API_KEY .venv/bin/python bench/memory_eval.py` — expect
   `abstention_rate` 1.0 and the metric keys listed in §3.
8. `wc -l bench/queries.jsonl` (79) versus `bench/results/summary.json`
   `metadata.query_count` (79). A corpus change without a new paired measurement
   invalidates the published table.
9. `cd gpui-memory-view && cargo test --offline` — expect 41 passed, 0 failed,
   0 warnings.
10. `python3 tools/settings/sync_installed_extension.py --check` — expect 6 OK.
    Refresh with `python3 tools/settings/sync_installed_extension.py` when a copy
    drifts (it writes to the installed extension directories).
11. `python3 tools/e2e/e2e_agentic.py --offline` — expect `PASS (13/13 checks)`.
    Workspace-local, no network; the oracle is git-ignored local material, so
    committed tests are the durable pin.
12. `PYTHONPATH=src python3 -m rhizoma_cli --help` — expect the subcommand list
    and exit code 0.
13. `env -u NAN_API_KEY .venv/bin/python bench/keyword_index_bench.py --sizes 500,2000,8000`
    — expect `correctness: true` and a p50 speedup; index and retrieval-level
    speedups are run-to-run observable — re-run to refresh.

Rules for this procedure (from the skill's Self-Improvement Detection set):

- A failed gate opens a bounded fix unit; never weaken a check to make it pass.
- Record drift in the local `docs/benchmark.md` before claiming a quality change.
- Any mismatch between an observed number and the number recorded here opens a
  fix unit that re-baselines the record — never the other way around.

## 5. Verdict

The verdict is the parent's recorded decision, quoted verbatim as the decision
of this sweep (not a writer inference):

> **LTS-ready for internal engineering use at `2ede01e`** — every gate above is
> green (0 failures, 2627 tests + 197 subtests, zero required dependencies,
> offline-deterministic).
>
> **Not LTS-ready for external distribution** — no CI/release pipeline, no
> external user surface, published-corpus quality gains for the memory/wiki/
> reflection layers unmeasured (own-scenario only), rendered GPUI pixels
> unverified (macOS Screen Recording permission blocks screenshots),
> mutation/metamorphic evidence covers selected modules only with one documented
> equivalent survivor, the e2e oracle is local-only (git-ignored `tools/e2e`),
> metamemory confidence under-confident (ECE 4/7 ≈ 0.571), vector backends
> deferred on their measured reopen condition, and the benchmark evidence record
> `docs/benchmark.md` is local-only.

## 6. Known gaps and reopen conditions

Each gap caps the verdict; each carries the condition that reopens or clears it.

| Gap | Label | Reopen / clear condition |
| --- | --- | --- |
| No CI/release pipeline, no external user surface | `[verified]` (scorecard Delivery 7.5) | An external-distribution requirement appears, or a CI/release surface is built and green. |
| Published-corpus quality gains for memory/wiki/reflection layers unmeasured (own-scenario only) | `[verified]` (skill scorecard Known gaps) | A paired measurement on the current corpus with numbers recorded in `docs/benchmark.md`. |
| Rendered GPUI pixels unverified (demo binary launches and quits cleanly; macOS Screen Recording permission blocks screenshots) | `[verified]` (skill scorecard Delivery) | Screenshots become obtainable (permission granted) and the rendered view is recorded. |
| Mutation/metamorphic evidence covers selected modules only; one documented equivalent survivor (`candidate_store` `251:41`) | `[documented]` (equivalence of the mutant is documented in the skill record; mutation score is not a real-fault rate) | Extend mutation coverage to more modules; an optional harness allowlist for known-equivalent mutants is a future step, not a requirement. |
| E2e oracle local-only (`tools/e2e` git-ignored); MCP curation tools pinned by committed tests only | `[verified]` | A committed, tracked e2e contract is added, or the local-only status is explicitly accepted as durable. |
| Metamemory confidence systematically under-confident (ECE 4/7 ≈ 0.571 after the recency term) | `[verified]` (skill scorecard Known gaps) | Recalibration measured and recorded; the ECE figure improves. |
| Vector backends deferred | `[documented]` (deferred on their measured reopen condition) | A semantic ANN bottleneck is measured; until then they stay deferred. |
| Benchmark evidence record `docs/benchmark.md` is local-only (untracked, git-ignored) | `[verified]` (skill Hard Rules / Decision Gates) | A tracked evidence record replaces the citation, or the local-only status is explicitly accepted per the skill rule. |
| Gate regressions / record drift | `[inferred]` (operational rule) | Any gate failing opens a bounded fix unit; a suite-count change requires re-baselining README and this record; a dependency change violates criterion 2 and reopens the whole validation. |

This record is a snapshot at `2ede01e`: refresh it when the scorecard or a
delivery surface changes (the skill re-audit rule), re-running §4 and copying
the new observed numbers verbatim.

## 7. Evidence

Label discipline per `design/memory-architecture.md` Evidence: `verified` = we
checked it and observed the output; `documented` = a repo fact stated in a
record (skill, design doc); `inferred` = our reasoning. No comparative
percentage claims anywhere (S18).

Observed at `2ede01e` on 2026-12-18 by the parent during this sweep — all
`[verified]`:

- `.venv/bin/python -m pytest` → `2627 passed, 197 subtests passed in 56.94s`,
  exit 0.
- `tests/test_packaging.py` → 24 tests pass; `dependencies = []`; every `src/`
  module in `py-modules`.
- `env -u NAN_API_KEY .venv/bin/python bench/metamorphic_eval.py` → 6/6
  relations passed.
- `env -u NAN_API_KEY .venv/bin/python bench/defect_bank.py` → seeded 10,
  detected 10, detection_rate 1.0 (over self-seeded faults, never beyond).
- Mutation `context_builder`: killed 12/12, mutation_score 1.0, survivors [].
- Mutation `candidate_store`: killed 11/12, mutation_score 0.916667; survivor
  `251:41` is the documented genuine equivalent mutant (`[documented]` in the
  skill record); Wilson95 upper 0.985135.
- `env -u NAN_API_KEY .venv/bin/python bench/memory_eval.py` → `abstention_rate`
  1.0 (6/6 abstention correct); metric keys current_fact_hit/obsolete_recovered
  at 1/5/10, conflict_resolved, tokens, latency present.
- `wc -l bench/queries.jsonl` → 79; `bench/results/summary.json`
  `metadata.query_count` → 79.
- `cd gpui-memory-view && cargo test --offline` → 41 passed (14+11+6+9+1),
  0 failed, 0 warnings.
- `python3 tools/settings/sync_installed_extension.py --check` → 6 OK.
- `python3 tools/e2e/e2e_agentic.py --offline` → PASS (13/13 checks), exit 0
  (oracle local-only: `tools/e2e` is git-ignored).
- `PYTHONPATH=src python3 -m rhizoma_cli --help` → subcommand list, exit 0.
- `env -u NAN_API_KEY .venv/bin/python bench/keyword_index_bench.py --sizes 500,2000,8000`
  → `correctness: true`; parent observed index p50 speedup ~58.2x at the largest
  size and retrieval-level ranking speedup ~1.14x (p50) / ~1.09x (p95) —
  run-to-run observable, re-run to refresh.

Re-confirmed by the writer of this guide at `92b2add` (docs-only on top of
`2ede01e`) on 2026-12-18 — `[verified]`:

- `.venv/bin/python -m pytest tests/test_packaging.py tests/test_canonical_skills.py`
  → 27 passed, exit 0 (24 packaging + 3 canonical-skills, consistent with the
  parent's packaging count).
- `python3 tools/settings/sync_installed_extension.py --check` → 6 OK, exit 0.
- `python3 tools/e2e/e2e_agentic.py --offline` → PASS (13/13 checks), exit 0.
- `PYTHONPATH=src python3 -m rhizoma_cli --help` → subcommand list, exit 0.
- `wc -l bench/queries.jsonl` → 79; `summary.json` `metadata.query_count` → 79.

The full suite, the self-improvement instruments, mutation checks, memory eval
and the Rust crate were not re-run by the writer (bounded re-confirmation of
quick gates only); their numbers are the parent's observed results at `2ede01e`.

Verdict (§5): the parent's recorded decision, not a writer inference. The gaps
in §6 are drawn from the skill scorecard's Known gaps and the scorecard's own
labels; the operational rule row is `[inferred]` from the skill's
Self-Improvement Detection contract.

Date/HEAD of this snapshot: 2026-12-18, validation HEAD `2ede01e`. This is a
snapshot to be refreshed when the scorecard or the delivery surface changes —
re-run §4 and copy the new observed numbers verbatim.