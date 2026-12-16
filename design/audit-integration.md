# Integration audit and convergence analysis (S11)

Tracked record for the 2026-12-16 request (`odd/tasks/audit-improvements.md`, specs S1–S18,
task T7): the integration audit of JAI Context Retrieval against the local AI suite, plus the
convergence analysis of the follow-up memory material (L2). Evidence labels follow the workspace
evidence rule: **verified** (measured or read in this repository), **documented** (a user-provided
summary of Anthropic *Components of Agent Memory*, Mastra Observational Memory, EverMemOS processes
and LongMemEval — not independently verified here), **inferred** (our mapping). Commit SHAs are from
the feature document's tasks table; the library itself carries no dependency beyond the standard
library (`pyproject.toml` `dependencies = []`).

## 1. Spec-to-module map (S1–S18)

| S# | Requirement (abbreviated) | Shipped surface | Commit | Status |
| --- | --- | --- | --- | --- |
| S1 | Multilevel memory L0–L5 (working, short-term, long-term, knowledge, episodic, relational) | `src/memory_stack.py` `FUNCTIONAL_LEVELS` adapters + `MemoryStack` composition | `4b10816` | shipped — functional stdlib adapters; JAI is the cross-level retrieval engine, the levels are composed by the host |
| S2 | Separate memory from knowledge (per-source rules) | `src/candidate_store.py` source-kind taxonomy, scope normalization, visibility/permission matching | `315e49c` | shipped |
| S3 | Agent-contextual retrieval (per-agent filters) | scope filters (`kind`, `project`, `user`, `agent`, `visibility`, `min_trust`, `since`/`until` over `created_at`) on `smart_search`, `find_related`, `ContextRetrieval`, MCP tools, settings bridge and Pi | `c956d67` | shipped |
| S4 | Large-corpus retrieval: measure before adding a vector index | `bench/scaling_bench.py` linear-scan measurement | `cd75bc7` | measured (§5.2); vector index deferred with the measurement attached |
| S5 | Permanent evaluation (correct memory? obsolete? contradictions? irrelevant? tokens? time? missed?) | permanent evaluation metrics (tokens consumed, irrelevant injected, missed) + judged scenario classes | `cd75bc7`, `ab0fb39` | shipped (bench); obsolete/contradiction coverage via §5.3 and §5.5 |
| S6 | Context builder (definitive context, token limits, priorities) | `src/context_builder.py`; facade `ContextRetrieval.context(query, max_tokens, scope, top_k)`; MCP/Pi tool `build_context` | `5bcefef`, `247b888` | shipped |
| S7 | Memory manager (owner of save/update/delete/keep) | `src/memory_manager.py` `MemoryManager` with ownership ledger and decision log; `apply_reflection(report)` persists a dreaming-pass report through the same lifecycle rules | `5387d67`, `5df138d` | shipped |
| S8 | Memory consolidation (conversations/experiences → durable knowledge) | `MemoryManager.consolidate(episode_keys)` — deterministic merge, provenance, idempotent | `5387d67` | shipped |
| S9 | Local-first (local endpoints, local caches, no leakage) | `JAI_CTX_LOCAL_ONLY` guard rejecting non-loopback embed/rerank endpoints (`8a14a9f`), enforced at every construction boundary including directly built `ProviderConfig` and `OPENAI_BASE_URL` (`ce3d723`), `localOnly` settings-bridge passthrough; auto-selection degrades to keyword under a rejected config (`b162b83`, T16) | `8a14a9f`, `ce3d723`, `b162b83` | shipped |
| S10 | Own benchmarks before critical adoption | in-repo bench lab, scaling measurement, own memory scenario | `cd75bc7`, `d074e06` | shipped |
| S11 | Integration audit (adopt / adapt / build, no duplicated functionality) | this document | T7 (commit 8) | shipped here |
| S12 | When to remember, when to modify, avoid degradation (conflict resolution, temporal graphs, original-record consultation) | `src/memory_reflection.py` — classification through `contradiction` + temporal info; supersede closes the old validity window; original traces never modified | `6192453` | shipped as an explicit callable pass (no background observer, decision D1) |
| S13 | Dreaming (review experiences, reorganise, correct errors) | `memory_reflection.reflect(episodes, current_records, extractor=None, now=None)` — injectable extractor, no LLM inside the library; measured offline by `bench/reflection_eval.py`; `MemoryManager.apply_reflection` persists reports through the lifecycle rules | `6192453`, `cd2a13e`, `5df138d` | shipped |
| S14 | Episodic Trace Formation → Semantic Consolidation → Reconstructive Recollection | episodes ingested as episodic records → `MemoryManager.consolidate` → retrieval over retained records (`smart_search` / `find_related`) | `5387d67`, `6192453` | shipped mapping — **inferred** (our reading of EverMemOS processes onto shipped modules; not a claim that the modules implement EverMemOS) |
| S15 | Memory evolution (what deserves remembering, what is obsolete, resolving contradictions) | reflection promote/skip/merge/supersede/flag + `contradiction` verdicts + temporal relevance; keyword score ties now break toward the more recent record, and the invalidation stage applies on the keyword branch with facade wiring | `6192453`, `83435c4` | shipped; `unknown` verdicts are flagged for human review, never silently accepted; obsolete-recovery ordering measured in §5.5 |
| S16 | Light, optimised, tested | zero dependencies, stdlib-only modules, test-first delivery, order-independence fix, packaging coverage test (`tests/test_packaging.py`: every `src/` module in `py-modules`, `provider_config` included) | `8643adc`, `639e1ef` (+ all task commits) | shipped; suite observed green in §5 and README |
| S17 | Long-term memory evaluation | `bench/memory_eval.py` — own deterministic offline scenario, LongMemEval-inspired; reflection pass measured by `bench/reflection_eval.py`; obsolete-recovery before/after measured in §14 | `d074e06`, `cd2a13e`, `83435c4` | shipped — not LongMemEval: no external dataset, no dependency |
| S18 | No cross-benchmark percentage comparison | enforced in `bench/README.md`, this document and the scorecard: no comparative percentage claims anywhere | — | shipped as discipline |

Pre-audit components the audit recommended incorporating directly were already shipped and stay
reused unchanged: fusion and tiering, embedding/rerank caches, temporal relevance
(`src/memory.py`), contradiction invalidation (`src/contradiction.py`), memory relations
(`src/memory_graph.py`), dedup, query routing, telemetry, wiki form (`src/wiki_form.py`) and the
pluggable graph ports (`src/graph_ports.py`, opt-in Neo4j adapter behind its gate).

## 2. Adopt / adapt / defer

| Component | Decision | Where it landed / why |
| --- | --- | --- |
| Smart search, semantic embeddings, rerank, embedding cache, temporal relevance | adopt | already shipped; reused as-is, no reimplementation |
| Memory relations | adapt (progressive) | `MemoryGraph` + graph ports shipped, opt-in, curated relations only — never inferred |
| Contradiction detection | adapt, with supervision | `InvalidationStage` plus the reflection pass classifies through `contradiction.decide`; `unknown` is flagged for a human, never silently accepted |
| Wiki / wikilinks | evaluate | `src/wiki_form.py` shipped as the neutral Markdown interchange format; evaluation result: kept as interchange, not as the memory store |
| Memory Stack | use as development base | functional L0–L5 adapters shipped on top of the port/registry seam (`4b10816`) |
| Graph ports (Neo4j et al.) | evaluate per need | opt-in adapter shipped behind the recorded three-part gate (`design/neo4j-local-support.md`); default registry stays stdlib-only |
| Memory manager, context builder, agent memory isolation, memory consolidation | build our own (do not duplicate) | all four shipped: `5387d67` (manager + consolidation), `5bcefef`/`247b888` (builder), `c956d67` (isolation via scope), `5387d67`/`6192453` (consolidation + reflection) |
| Vector index (Qdrant / SQLite vector extensions) | defer, with the measurement attached | §5.2: the linear scan scales linearly and answers in well under 50 ms at 8 000 documents; reopen condition in §4 |
| Always-on background observer / scheduler / async extraction | defer (decision D1) | reflection is an explicit, callable, injectable step the host may schedule; the library adds no daemon |
| External benchmark datasets, comparative percentages | defer (S18) | own deterministic scenario only; third-party numbers stay `documented` and are never compared |
| Efficient MoE models (L2 item "Youtu-VL 2.0") | defer | model-layer concern, out of scope for this retrieval/memory library |

## 3. Convergence analysis (L2 material)

| Reference | What it says | Convergence with this repo | Label |
| --- | --- | --- | --- |
| Anthropic — *The Components of Agent Memory* | memory notes, hierarchies, consolidation, dreaming, update and correction of memories | memory notes ↔ `WikiNote`/`Observation` records; hierarchies ↔ `FUNCTIONAL_LEVELS` L0–L5; consolidation ↔ `MemoryManager.consolidate`; dreaming ↔ `memory_reflection.reflect`; update/correction ↔ supersede windows in `contradiction` + reflection | reference `documented`; mapping `inferred` |
| Mastra — Observational Memory | observations consolidate over time instead of relying only on vector search per interaction | the reflection pass + consolidation move memory from per-query retrieval toward durable, corrected records | reference `documented`; the 94.87 % LongMemEval figure is `documented` and is not compared (S18) |
| EverMemOS | three processes: Episodic Trace Formation, Semantic Consolidation, Reconstructive Recollection | maps onto episodic records → `consolidate` → retrieval over retained records (§1, S14) | processes `documented`; mapping `inferred`; the 93 % LoCoMo figure is `documented` and is not compared (S18) |
| LongMemEval | benchmark for whether an agent really remembers earlier conversations | inspired `bench/memory_eval.py`: our own deterministic offline scenario, no dataset download, no dependency | benchmark `documented`; our scenario `verified` (measured here, §5.3) |
| Agent Zero — 95.6 % figure | mentioned in the L2 material | recorded only as an unconfirmed-equivalence claim; no comparison made | `documented`, unverified |

The generational framing in the L2 material (RAG → persistent memory + contextual retrieval →
agents that observe, remember, consolidate, correct and evolve their own memory) places this
library at the second generation, with the reflection pass as a deliberately light, explicit step
toward the third. The third generation's background observer is not adopted: keeping the library
light, optimised and tested (S16, decision D1) means the observer step is callable and injectable,
and the host decides whether and when to schedule it.

## 4. The "light" boundary and reopen conditions

The boundary this audit may not cross: **zero dependencies** (`dependencies = []` unchanged),
keyword fallback working with no API key, **no scheduler or daemon**, **no vector index**, no
external dataset, no default-path import of an external driver, technical artifacts in English.

Reopen conditions (each needs a measured trigger, not a preference):

| Feature | Reopens when |
| --- | --- |
| Vector index | `bench/scaling_bench.py` re-run at larger corpus sizes shows the linear scan becoming a measured bottleneck, against pre-registered thresholds (S4: measure first, never preventively) |
| Background observer / scheduler | the host needs asynchronous consolidation; the library keeps `reflect()` explicit and injectable so the host can schedule it without a library change |
| Graph database (Neo4j) | the three-part gate recorded in `design/memory-architecture.md` (measured advantage, human waiver of the zero-dependency gate, license review) |

## 5. Measured numbers (from the local record)

`docs/benchmark.md` is the **local-only (untracked) evidence record**; the figures below are copied
from its §11–§14 and are **measured in this repository** on 2026-12-16 — one machine,
offline/subset runs, one run each, no spread. They move no published figure.

### 5.1 Permanent evaluation metrics (§11.1, offline run, keyword arm only, 79 queries, 0 requests)

recall@1 0.430, recall@5 0.570, recall@10 0.627, mrr@10 0.584, ndcg@5 0.541; latency p50 0.055 ms
/ p95 0.070 ms. Engram first stage: reachability@40 0.722, recall@40 0.671. New evaluation metrics:
tokens consumed mean 144.4 / total 11 407 (the documented stdlib whitespace-split estimate, not a
model tokenizer); irrelevant injected mean 9.10 (rate 0.910 — with a 10-item window and 1–2 judged
targets per query this is the harness restating that most of the window is unjudged filler);
missed mean 0.44 / total 35. Judged scenarios from the same run: `temporal` and `contradictorias`
targets both retrieved at rank 1 (one observation on a 70-document corpus, keyword arm only).

### 5.2 Linear-scan scaling (§11.2, `bench/scaling_bench.py`, offline, seeded)

| corpus | p50 | p95 | mean |
| ---: | ---: | ---: | ---: |
| 500 | 2.9 ms | 3.6 ms | 3.0 ms |
| 2 000 | 11.8 ms | 12.9 ms | 11.9 ms |
| 8 000 | 47.4 ms | 48.3 ms | 47.4 ms |

A 16× corpus (500 → 8 000) costs 16.2× the p50: the scan scales linearly as designed. The measured
answer to S4 at this size is **defer** — no vector index added, no dependency introduced.
Extrapolation past 8 000 documents is inference, not measurement.

### 5.3 Long-horizon conversational memory scenario (§12, `bench/memory_eval.py`, seed 42, top_k 10)

current_fact_hit@1 0.0, @5 1.0, @10 1.0; obsolete_recovered@1/@5/@10 1.0 (lower is better);
conflict_resolved 1.0 (8/8 pairs with the right invalidation state); missed 0; tokens consumed
total 436 / mean 109.0 (stdlib estimate); latency p50 0.073 ms / p95 0.086 ms; corpus 22 documents
/ 6 sessions / 4 queries. Component-level evidence from the same run: invalidation scores exactly
the five obsolete/contradicted ids 0.0 ("scored 0.0, not deleted"); temporal relevance boosts the
migrated fact 0.0630 against the obsolete 0.0125 (ordering correct 4/4); the supersede graph
records 5 edges and recovers each successor 4/4; the project-scoped query returns only that
project's documents.

### 5.4 Reflection / dreaming pass evidence (§13, `bench/reflection_eval.py`, seed 42)

Twelve episodes over six sessions plus one seed record, driven through `memory_reflection.reflect`
with its default extractor at a pinned instant; three passes (initial, repeat, determinism repeat).
Measured: resolution_accuracy **1.0** (7/7 families — promoted / merged / superseded / skipped /
flagged all resolve to their expected outcome through the shipped rules); pass-1 counts
6/1/2/2/1 (promoted/merged/superseded/skipped/flagged over 12 candidates); idempotency — pass 2
adds **0** promotions, merges or supersessions, the 9 already-recorded episodes skip as
`already-reflected`, and pass 3 reproduces pass 2 exactly; provenance retention **1.0** (9/9 derived
records carry their episode ids; manager read-back 6/6 with the `reflected` tag); history retention
**2/2** supersessions closed and kept, **0** records deleted; unknown flag rate 0.083 (exactly the
unknown family, never silently accepted); tokens consumed 73 (stdlib estimate); latency p50 0.098 ms
/ p95 0.252 ms. Limits: one 12-episode scenario, one machine, one run; only the latency varies.

### 5.5 Obsolete-recovery ranking fix, measured before/after (§14, `bench/memory_eval.py`, seed 42)

The §5.3 failure measured by T22 repaired: on the offline keyword path the obsolete and migrated
facts tied on keyword overlap and stable arrival order put the obsolete end of every chain first.
The fix keeps the primary sort by score and, on equal scores, prefers the more recent record read
from the row's own temporal view; rows without dates keep arrival order, `keyword_score` never
moves, and the frozen ten-key contract does not grow. The opt-in invalidation stage now also
applies on the keyword branch (scored `0.0`, never filtered), and the `ContextRetrieval` facade
wires its recorded invalidation sidecar into the default retriever it constructs.

| metric | before | after |
| --- | ---: | ---: |
| current_fact_hit@1 | 0.0 | **1.0** |
| obsolete_recovered@1 | 1.0 | **0.0** |
| obsolete_recovered@5 / @10 | 1.0 | 1.0 (unchanged — honest: the superseded fact is still in the window at rank 2; it is scored, not deleted, and the metric counts presence) |
| current_fact_hit@5 / @10 | 1.0 / 1.0 | 1.0 / 1.0 |
| conflict_resolved | 1.0 | 1.0 |
| missed | 0 / 0.0 | 0 / 0.0 |
| tokens_consumed (total / mean) | 436 / 109.0 | 432 / 108.0 (the head of the ranking moved) |
| latency p50 / p95 | 0.125 / 0.188 ms | 0.087 / 0.128 ms (machine values, vary run to run) |

Limits: one scenario, one seed, one machine, one run per side; the bench's synthetic rows now carry
the same `_temporal` projection real `EngramSource` candidates carry, so the evaluated path ranks
like the production keyword path. The fix is measured on the keyword path of our own scenario —
the pinned 75-query baseline (`bench/results/summary.json`) is untouched and the semantic path's
ordering is unchanged by this work. The invalidation stage and facade wiring are not exercised by
this bench (they have their own pins in `tests/test_contradiction.py` and
`tests/test_obsolete_ranking.py`), so the figures are evidence for the ordering fix alone.
No comparative percentage claim (S18).

## 6. Honest caveats

- **The `obsolete_recovered` limitation of §5.3 was real and is now repaired on the keyword path.**
  §5.3 measured the obsolete fact ranking first on keyword-only retrieval (keyword ties broken by
  arrival order). T22 (`83435c4`) repairs the ordering — tie-break toward the more recent record,
  invalidation stage applied on the keyword branch, facade wiring of recorded invalidations — and
  §5.5 measures the before/after: `current_fact_hit@1` 0.0 → 1.0, `obsolete_recovered@1` 1.0 →
  0.0. The honest residue: `obsolete_recovered@5/@10` stay 1.0 because a superseded record is
  scored, never deleted, and the metric counts presence in the window (rank 2 on every query). The
  semantic path's ordering is unchanged, and the published 75-query baseline is untouched.
- **No cross-benchmark percentage comparison (S18).** Mastra's 94.87 % (LongMemEval), EverMemOS's
  93 % (LoCoMo) and the unconfirmed 95.6 % attributed to Agent Zero are different tests on
  different models; they are recorded as `documented` claims and are never compared here, and none
  of them is our measurement.
- **Token counts are a stdlib heuristic.** `tokens_consumed` is the documented whitespace-split
  estimate imported from `run_benchmark`, not a model tokenizer.
- **All §5 figures carry their run limits**: one machine, subset/offline runs, one run each,
  synthetic corpora in the scaling and memory scenarios; the semantic arms were out of scope
  (no key, shared budget). The full record with method and caveats is the local-only
  `docs/benchmark.md`.
- **T16 (optional follow-up, committed as `b162b83` during review):** `_auto_select_provider`
  degrades to the keyword pool with `_auto_fallback_reason="local_only_rejected"` under a
  violating local-only configuration — explicit construction still raises the named error, strict
  mode still raises, and the MCP openai probe answers `False` offline (a URL classification, never
  a network probe). Its tests pass in the suite; the tasks table row still shows no commit, so the
  parent should record `b162b83` against T16.
- **Follow-up units after T7 (committed):** T17 measured reflection evidence
  (`bench/reflection_eval.py`, `cd2a13e`, §5.4 above); T18 the offline e2e integration scenario
  (`tools/e2e/e2e_agentic.py --offline` → PASS 13/13 checks, workspace-local; the harness is
  local-only material, tasks-table commit slot "15"); T19 the test-side repairs and packaging
  coverage (`639e1ef`: pool-width scope fakes, `provider_config` in `py-modules`,
  `tests/test_packaging.py`). Then T21 the `MemoryManager.apply_reflection` + `reflect` glue
  between the dreaming pass and the lifecycle owner (`5df138d`, 15 new manager tests); T22 the
  obsolete-recovery ranking fix with measured before/after (`83435c4`, §5.5 above,
  `tests/test_obsolete_ranking.py`); and T23 this docs/evidence refresh. T20 (`8631464`) added the
  independent verifier's durable regression test (`tests/test_local_only.py`: under the guard, a
  non-guard config error such as a malformed `JAI_CTX_TIMEOUT` still raises from `SmartRetrieval`
  auto-selection — only the guard's own named error degrades to keyword). With all of them the full
  suite is green: **1543 passed, 186 subtests**.

## 7. Where this leaves the suite

The audit's proposed division of responsibilities holds: the suite's orchestrator and memory
manager own what is kept; this library owns retrieval, ranking, context assembly and the light
memory-lifecycle pieces it shipped (manager, consolidation, reflection); the context builder packs
what the model receives. The four "build our own" recommendations from the audit are shipped
(S7, S6, S3-isolation, S8/S12–S15), the direct-reuse components were already shipped, and the
deferred items carry their measurements and reopen conditions rather than opinions.