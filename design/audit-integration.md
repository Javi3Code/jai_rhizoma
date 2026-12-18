# Integration audit and convergence analysis (S11)

Tracked record for the 2026-12-16 request (`odd/tasks/audit-improvements.md`, specs S1–S18,
task T7): the integration audit of JAI Context Retrieval (now **Rhizoma**) against the local AI suite, plus the
convergence analysis of the follow-up memory material (L2). **Rhizoma rebrand note:** the product was
renamed after this audit; the records below keep their historical commit facts, and the compatibility
chain is: legacy import shims (`smart_retrieval`, `jai_context_retrieval`, `jai_cli`), env chain
`RHIZOMA_*` > `JAI_CTX_*` > `NAN_*` > default, settings chain `rhizoma.json` →
`jai-context-retrieval.json` → `smart-retrieval.json`, CLI alias `jai-ctx` for `rhiz`, MCP legacy shim
`tools/mcp/jai_context_retrieval_mcp.py`, legacy schema `jai-memory-view/1` accepted beside
`rhizoma-view/1`, and the unchanged derived state dir `~/.engram/smart-retrieval/`. Evidence labels follow the workspace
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
| S9 | Local-first (local endpoints, local caches, no leakage) | `RHIZOMA_LOCAL_ONLY` guard (shipped as `JAI_CTX_LOCAL_ONLY` at `8a14a9f`) rejecting non-loopback embed/rerank endpoints, enforced at every construction boundary including directly built `ProviderConfig` and `OPENAI_BASE_URL` (`ce3d723`), `localOnly` settings-bridge passthrough; auto-selection degrades to keyword under a rejected config (`b162b83`, T16) | `8a14a9f`, `ce3d723`, `b162b83` | shipped |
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
| Vector index | `bench/scaling_bench.py` re-run at larger corpus sizes shows the linear scan becoming a measured bottleneck, against pre-registered thresholds (S4: measure first, never preventively) — **triggered** by the 2026-12-17 P3 run (§5.10.1); resolved by the opt-in exact keyword index, Qdrant-class backends stay gated on a measured semantic ANN bottleneck |
| Background observer / scheduler | the host needs asynchronous consolidation; the library keeps `reflect()` explicit and injectable so the host can schedule it without a library change |
| Graph database (Neo4j) | the three-part gate recorded in `design/memory-architecture.md` (measured advantage, human waiver of the zero-dependency gate, license review) |

## 5. Measured numbers (from the local record)

`docs/benchmark.md` is the **local-only (untracked) evidence record**; the figures below are copied
from its §11–§19 and are **measured in this repository** on 2026-12-16 — one machine,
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

### 5.6 The self-improvement wave (T24–T30, specs S19/S20, §15–§19)

The self-improvement wave (branch `feature/self-improvement-evals`, HEAD `626deaa`) answers S19
«aprender a hacer pruebas que reflejen defectos o ROI par a automejora» and S20 «detectar caminos
nuevos que mejoran y abren puertas». Every instrument is offline, stdlib-only, deterministic and
dependency-free; none touches the published corpus; none compares against another benchmark (S18).
Tool outputs and numbers below are **verified** (measured here, re-run at review); the scientific
references are **documented** (web research, not independently verified here); the mapping of each
instrument onto S19/S20 is **inferred**.

| Task | Commit | Instrument | Measured (verified) | Caveats |
| --- | --- | --- | --- | --- |
| T24 | `e7a8209` | `bench/metamorphic_eval.py` (§15) | 6/6 metamorphic relations pass on healthy code: MR-1 irrelevant-doc invariance; MR-2 scope monotonicity; MR-3 `tokens_used` monotonicity (Option A — documented boundary: the skip-continue packing design's included-set counterexample, budget 15 → `[C]`/7 tokens vs 16 → `[A]`/16 tokens, recorded as a boundary not a failure); MR-4 corpus-order invariance; MR-5 supersession (invalidated scored 0.0, below current); MR-6 weaker duplicate-invariance + `build_context` duplicate drop. 20 tests. | pass/fail on the healthy path only — fault detection is the defect bank's job (§5.6 T28) |
| T25 | `fccba76` | `bench/mutation_check.py` (§16) | seeded stdlib AST mutation check: `context_builder` 7/12 killed = **0.583** (Wilson95 [0.320, 0.807], 22 generated); `candidate_store` 4/12 killed = **0.333** (Wilson95 [0.138, 0.609], 88 generated). Survivor backlog recorded as improvement backlog: `context_builder` lines 56/57/61/199/209; `candidate_store` lines 195/251/388/596/735/763/766. 13 tests; runtime ~1.5 s + 3.6 s. | mutation score is not a real-fault rate (Just et al. FSE 2014; Papadakis et al. ISSTA 2018 — `documented`); the scores are low and the survivor lines are the honest improvement input |
| T26 | `2b1fd2b` | `bench/stats_compare.py` (§17) | stdlib paired bootstrap CI + two-sided permutation test + verdict; verified reproducible examples recorded in `docs/benchmark.md` §17 (the T26-time example — mean_diff 0.275, CI [0.185, 0.365], p 0.00170, `b_better` — could not be re-run: its input vectors were not stored; see §17's note). 56 tests with `paired_eval`. | a paired comparison for gating decisions — not a quality claim, and not a cross-corpus statement |
| T27 + T30 | `ac0d0c4`, `626deaa` | `bench/memory_eval.py` ability slices (§18) | `information_extraction` hit@1/5/10 1.0; `multi_session_reasoning` 2/2 = 1.0; `temporal_reasoning` 4/4 pairs + 4/4 chains; `knowledge_update` 5/5 = 1.0 with `obsolete_recovered@1` 0.0; `abstention` 6 queries, `abstention_rate` 1.0, `strict_empty_ranking_rate` 0.0 → 1.0 after T30's keyword abstention (scored-candidates-only rule; unscored pools unchanged). Existing pinned metrics unchanged (`current_fact_hit@1` 1.0, `obsolete_recovered@1` 0.0, @5/@10 1.0, missed 0, tokens 432, `conflict_resolved` 1.0). | LongMemEval-shaped own scenario, not LongMemEval (S17); no comparative percentage claim (S18); abstention measured on the keyword path of our own scenario |
| T28 | `a1a9a04` | `bench/defect_bank.py` (§19) | 10 seeded faults, 10/10 detected = **detection_rate 1.0**: stale-fact-wins, scope leak, private leak, expired returned, budget overflow, duplicate sections, invalidation ignored, provenance dropped, consolidation reapply, supersession deleting old. 17 tests. | detection rate is over self-seeded faults (Boehm & Port 2002 method — `documented`); it proves the checks fire on these faults, not fault-space coverage |

T29 is this docs/evidence refresh. Reference set (**documented**, from web research): mutation
testing — Just et al., FSE 2014 and Papadakis et al., ISSTA 2018 (the mutation-score-vs-real-faults
caveat); metamorphic testing — Zhou et al. / Segura et al.; paired bootstrap — Dror et al., ACL 2018
and Koehn 2004; LongMemEval — Wu et al., ICLR 2025, `arXiv:2410.10813` (the five abilities whose
reporting shape §18 mirrors); seeded-defect method — Boehm & Port 2002.

Suite state with the wave: **1628 passed, 186 subtests**, zero failures; installed-extension sync
6 OK; corpus 79 queries / published baseline 75 unchanged.

### 5.7 The brain-memory wave (T31–T40, `odd/tasks/brain-memory.md`, specs S1–S12)

The brain-memory wave maps living-being memory/experience concepts onto shipped modules; the
concept map and the out-of-scope boundaries with their reopen conditions live in
`design/memory-architecture.md` (*Brain-memory wave: concept map and recorded boundaries*). Every
wave module is stdlib-only, inert by default and listed in `py-modules` (S2); the frozen result
contract is untouched (S3); every number is an own-deterministic-scenario metric — never a quality
claim, never a cross-benchmark comparison (S18). The wave's full measured record lands in the
local-only `docs/benchmark.md` §20–§26 (recorded by T51). Module facts are **verified** (read in this
repository); the mapping of biological vocabulary onto shipped modules is **inferred** — a
metaphor, never a biological claim.

New bench slices added to `bench/memory_eval.py` as top-level keys (the pinned `metrics` keys and
values are unchanged): `calibration` (T32), `prospective` (T33), `procedural` (T34), `retention`
(T35), `activation` (T36), `schema` (T37), `transactive` (T38), `executive` (T39).

| Task | Commit | Module / surface | Measured slice (verified) | Limits |
| --- | --- | --- | --- | --- |
| T31 | `dfb597d` | `Observation.salience`/`valence` carried through the lifecycle; `MemoryManager.consolidate` aggregates salience by max and valence by mean | affective slice in `bench/reflection_eval.py`: aggregation accuracy (salience = max, valence = mean) under seeded nonzero metadata | affective metadata is a recorded signal, not experience; no ranking-contract change (S3) |
| T32 | `7daff62`, `13b6146` | `src/metamemory.py` — confidence from ranking results; `13b6146` lets it read the recency evidence the ranking's tie-break used | `calibration` slice: expected calibration error, reliability bins, abstention-confidence check | ECE over the own scenario's bins; one scenario, one seed |
| T33 | `ee0c5ae` | `src/memory_prospective.py` — intentions with time/event triggers, `due()`, injectable clock | `prospective` slice: exact, pinned scenario metrics | explicit curation only — never in the query path (S6) |
| T34 | `eb31465` | `src/memory_procedural.py` — ordered steps + success feedback | `procedural` slice: deterministic scenario metrics | deterministic and explicit-curation only (S7) |
| T35 | `89dafe7` | `src/memory_retention.py` — append-only archival/validity over recency/access/salience/invalidation | `retention` slice: retention vs availability over seeded items | never physical deletion (S8); archived items stay queryable |
| T36 | `91404d7` | `src/memory_activation.py` — spreading activation with per-hop and time decay over `MemoryGraph` | `activation` slice: chain + hub scenario metrics | opt-in; no ranking-contract key (S9) |
| T37 | `5ef4484` | `src/memory_schema.py` — deterministic episode→schema gist extraction | `schema` slice: compression vs coverage | deterministic extraction only; no model inside the library (S10) |
| T38 | `d881f74` | `src/memory_transactive.py` — who-knows-what index over existing scopes | `transactive` slice: multi-agent scenario metrics | read-only queries; scopes respected (S11) |
| T39 | `5c8c4c2` | L0 `WorkingMemoryAdapter` executive ops (`update`/`inhibit`/`release`/`active_ids`, capacity) + `MemoryManager.sources_for`/`origin_chain` | `executive` slice: seeded sequence — capacity overflow, LRU refresh, overflow eviction, in-place update, refusal on an evicted id; source-monitoring query over a manager lifecycle | suppression is reversible, never deletion; provenance queries are read-only (S12) |
| T40 | `83ff587` | this record + the `design/memory-architecture.md` concept map and boundaries | — (docs-only task) | the concept map is `inferred` mapping; biological references stay metaphor |

The §20–§26 measured record and the README / bench README / scorecard refresh land via T51 of
`odd/tasks/memory-os.md`; the brain-memory feature document's T41 and the GPUI feature document's
T45 docs tasks remain pending task IDs in those documents — T45's rendered-pixel verification stays
blocked by the macOS Screen Recording permission (see the visual verification limit below). The
embeddable GPUI memory-view crate `gpui-memory-view/` is the wave's visualization surface:
read-only, native canvas painting, no webview; its data contract consumes the shipped record fields
(salience, valence, confidence, validity windows, `contradiction.decide` verdicts). Shipped: T42
scaffold `6e38da4` (model validation, `LayerColumns` + `RadialRings` layouts, observatory
light/dark tokens, native canvas entity, demo binary, seeded fixture 16 nodes / 15 edges;
`cargo test --offline` 26 passed, `cargo build --offline` 0 warnings) and T43 full interactions
`400194c` (pure `ViewSession` state, `SwimlaneTime` layout, graphite palette, filter rail /
search / inspector / timeline / switchers / overlays, canvas text, arrow-key selection;
`cargo test --offline` 40 passed — 39 pure without the `ui` feature, 0 warnings), with the design
artboards `cc844ea` (`design/memory-view/`: 3 artboards + `design.json` + `GPUI-NOTES.md`) and the
stdlib Python exporter T44 `091422c` (`src/memory_view_export.py` + CLI `python -m memory_view_export`,
`jai-memory-view/1` JSON at the time (schema since renamed `rhizoma-view/1` in the Rhizoma rebrand, the legacy id still accepted), canonical ordering, atomic write, loud validation mirrored from `model.rs`;
42 exporter tests). Visual verification limit, recorded honestly: the demo binary launches OK
(window 1164×783, pid observed, quit clean) but screenshots of the rendered view are blocked by the
macOS Screen Recording permission — rendered pixels are unverified. The install preset `25e70e0`
ships the local omlx embeddings preset in `settings.example.json` (`http://127.0.0.1:8082/v1`,
`Qwen3-Embedding-8B-4bit-DWQ`, query instruction; rerank keys stay null), documented truthfully in
both READMEs with the code defaults and the legacy `NAN_*` chain unchanged (§23 of the local record).

### 5.8 Memory-OS wave and storage audit (T46–T51, `odd/tasks/memory-os.md`, specs S1–S8)

The memory-OS wave (2026-12-17) grows durable memory from the storage/memory audit evidence, not
opinion (S1): no duplicate storage stack without a measured need, zero dependencies and no network
preserved throughout (S8), and every number an own-scenario measurement (S18). The audit itself is
a read-only verification pass (`gentle-ai-verify`) at `091422c`; its findings and the wave units
that close them are **verified** (measured/read in this repository).

**Storage-audit findings.** The `EmbeddingStore`/`RerankStore` caches persist across restarts
(JSON snapshot + JSONL journal + compaction; rerank versioned v2); the cache key carries
fingerprint + text and **no scope**, and a verified probe found no cross-scope leak (vectors are
scope-invariant; the scope filter runs before ranking); endpoint/model change invalidates, corrupt
reads as empty, and the library default stays in-memory. There is **no ANN/vector index**: the
exhaustive keyword scan (`OPTIONAL_VECTOR_MODULES` never imported) measured p50 3.1 / 12.4 /
50.3 ms and p95 3.3 / 13.7 / 54.1 ms at 500 / 2 000 / 8 000 docs — linear (16× corpus → 16.4×
p50; §24 of the local record). `EngramSource` reads sqlite read-only (`mode=ro`); the
MemoryGraph sqlite sidecar is read-only in the facade with a one-hop budget and no delete/invalidate
verb; the MemoryManager ledger and the episodic adapter were in-memory (fixed by T46/T47 below);
working / short-term / relational / knowledge stay in-memory by design. Gaps recorded: no ACL
enforcement, no A2A envelope, no backup/migration, scheduler host-owned, sidecar version mismatch
read-as-empty (partially addressed by T50's loud registry errors).

**Task-to-commit map:**

| Task | Commit | Spec | Module / surface | Evidence (verified) |
| --- | --- | --- | --- | --- |
| T46 | `76e3a9d` | S2 | durable `MemoryManager` ledger — opt-in `path=`, versioned deterministic JSON, atomic replace after every mutation, create-on-write, loud on corrupt / unknown-version / wrong-shape; inert when no path is given | restart fidelity 34/34 exact values; consolidation idempotent across restart; 38 new tests |
| T47 | `60f1764` | S3 | `EpisodicMemoryAdapter(path=...)` — versioned JSON append-only log, atomic, loud errors | consolidation across restart without re-seed: 2/2 episodes, 1/1 consolidated record exact, provenance 2/2, duplicates 0; 27 tests |
| T48 | `bb7c9b0` | S4 | `src/memory_scope_guard.py` — `enforce_scope`, `GuardedCandidateSource`, `GuardStats`, `ScopeViolationError`; deny-unscoped default; opt-in enforcement with documented limits, never a silent leak | seeded scenario: raw 12/12 vs guarded 3/12, denied 9, 0 leaks; 20 tests |
| T49 | `2c33f6f` | S5 | `src/memory_envelope.py` — A2A portable envelope, `envelope_version` 1, `agent` + `created_at` required, scope travels, closed vocabularies, atomic write, append-only merge with `MergeReport`; transport ≠ auth documented, no network / signing / encryption | scenario: added 2 / already_present 1 / conflicting 1 records, relations 1/1/1, self-merge adds 0; 76 tests |
| T50 | `8d2c86c` | S6 | `src/memory_backup.py` — deterministic byte-identical zip bundles (`manifest.json`, `bundle_version` 1, per-file sha256/kind/recorded version), inspect, two-phase restore (validate-then-write), overwrite refusal naming the file, atomic no debris; kind registry from code (rerank 2, ledger 1, episodic 1, invalidations 1, wiki/provenance/links 1, envelope 1, sqlite graph 1 byte-verbatim; embedding/long_term/journal unversioned, documented); `migrate_sidecar` refuses unknown versions loudly (`UnsupportedSidecarVersionError`; no legacy migrations exist) | 4/4 sidecars checksum-exact across restore; repeat restore refused; overwrite 4/4 byte-equal; 47 tests |
| T51 | pending | S1, S7, S8 | docs/scorecard/§20+ records + full suite (this record and the local `docs/benchmark.md` §20–§26) | full suite 2351 passed / 186 subtests; sync 6 OK; corpus 79 / baseline 75 unchanged |

S7 (scheduler handoff) ships as documentation, not code: consolidation and reflection stay explicit
callable steps and scheduling remains a host decision — no daemon in the library.

**Deferral verdict (S8).** The vector backend (Qdrant etc.) stays **deferred** with a measured
reopen condition; the seam is `register_candidate_source`. The criterion is a measured trigger,
never a preference. **Updated by §5.10.1 (P3, 2026-12-17):** the original wording (≳50,000 docs
**or** p95 > 200–500 ms **or** a semantic ANN bottleneck) is superseded by the measured bracket —
p95 crosses 200 ms between 16 000 and 32 000 docs and 500 ms between 32 000 and 64 000 (64 000
measured p95 636.46 ms) — which **triggered** the reopen clause: the stdlib exact keyword index
(`src/keyword_index.py`, §5.10.2) shipped opt-in as the first answer; Qdrant-class vector backends
stay deferred unless a semantic ANN bottleneck is measured.

Suite state with the wave: **2351 passed, 186 subtests**, zero failures at HEAD `8d2c86c`;
installed-extension sync 6 OK; corpus 79 queries / published baseline 75 unchanged.

### 5.9 The DNA/RNA model (pointer)

The DNA/RNA layered memory model — DNA = durable source-of-truth records (manager
ledger, episodic log, sidecars, graph, envelope, backups, retention, schema,
salience/valence), RNA = content-addressed regenerable expression (embedding/rerank
caches, working/short-term, activation, metamemory confidence, transactive index),
translation = per-query output never persisted as truth (ranking/fusion, context
builder, scope guard) — is documented with a per-module map, measured evidence and
the common-sense invariants in `design/memory-architecture.md` (*DNA/RNA layered
memory model (source of truth vs derived expression)*). The recorded consequence:
embeddings are RNA — persistence is for speed, not truth; the plan is consistent
cache persistence across presets/transports plus opt-in pruning of stale
fingerprints, while the vector index was deferred under the measured reopen
condition (p95 54.1 ms at 8 000 docs, §5.8) — superseded by §5.10.1: the exact
keyword index is now shipped opt-in as derived RNA; Qdrant-class backends stay
deferred.

### 5.10 Product-scale wave (P1–P5, `odd/tasks/product-scale.md`, specs S1–S6)

The product-scale wave (2026-12-17, branch plan from `main` @ `e519033`) grows
the product from its shipped capabilities (S1): unified CLI, integration tools,
measured scale evidence and an adoption guide — every surface stdlib-only, inert
by default, `dependencies = []`, frozen result contract untouched (S6). The
measured record is the local-only `docs/benchmark.md` §27.

Earlier wave-window commits: `a8b5e98` (DNA/RNA model docs), `44cf56e`
(explicit `cachePath` preset), `01ab847` (opt-in `cache_maintenance`),
`e519033` (stores torn-line decode fix).

| Task | Commit | Spec | Module / surface | Evidence (verified) |
| --- | --- | --- | --- | --- |
| P1 | `20e2e99` | S2, S6 | `src/jai_cli.py` — unified product CLI `jai-ctx` (console script `jai_cli:main`, `python -m jai_cli`; module and script since renamed in the Rhizoma rebrand: `src/rhizoma_cli.py`, console script `rhiz`, legacy alias `jai-ctx`): `search`, `context`, `export-view`, `backup`, `restore`, `cache stats\|verify\|compact\|reset`, `envelope merge`; stable JSON stdout, exit codes 0/1/2, never prints credentials | 26 tests + 2 packaging pins (`py-modules`, console script); inertness pins exempt `jai_cli` as the explicit wrapper |
| P2 | `b50c68f` | S3, S6 | MCP server surface 3 → 6 tools: adds pure read-only `prospective_due`, `transactive_who_knows`, `schema_derive` (always published); the Pi extension keeps its three native registrations | 10 new test functions in `tools/mcp/test_jai_context_retrieval_mcp.py` (file since renamed `tools/mcp/test_rhizoma_mcp.py` in the Rhizoma rebrand); e2e oracle local-only (`tools/e2e` git-ignored) |
| P3 | measured | S4, S6 | `bench/scaling_bench.py` to 16k/32k/64k — the scale curve and the ANN reopen decision with real numbers | §5.10.1 below; verdict update in §27.3 of the local record |
| P3b | `6a18247` | S4, S6 | `src/keyword_index.py` — exact inverted index over the keyword scoring path + `bench/keyword_index_bench.py`; derived RNA, no persistence, opt-in, not wired into the default retrieval path | exact `keyword_score` equality at all six sizes; 28 tests; numbers §5.10.2 |
| P4 | `57a72f1` | S5, S6 | `design/integration-guide.md` — adoption/extension guide (surfaces, recipes, extension points, guarantees) | 153 lines; refreshed by P5 for six tools + measured verdict |
| P5 | this refresh | S1, S6 | docs/README/skill/scorecard refresh + full suite | 2466 passed / 186 subtests; sync 6 OK; corpus 79 / baseline 75 |

#### 5.10.1 Scale envelope and verdict update (P3, S4)

`bench/scaling_bench.py`, seed 42, 20 queries, top_k 10, 21.0 s wall: p50/p95 ms
at 500 docs 3.62/4.32; 2 000 14.05/16.28; 8 000 59.72/94.75; 16 000
126.80/182.42; 32 000 261.54/370.79; 64 000 507.55/636.46 — linear (128× corpus
→ 140× p50, 147× p95). p95 crosses 200 ms between 16 000 and 32 000 (bracket
measured; ≈17 500 interpolated, inferred) and 500 ms between 32 000 and 64 000
(≈47 600, inferred); the ≳50 000 clause is met at 64 000.

**Verdict update:** the documented p95/corpus reopen clauses (§5.8's deferral
condition) are now **triggered** — a specialized index is justified rather than
deferred. Qdrant is still not required: the stdlib exact keyword index is the
first answer; the semantic ANN bottleneck clause remains untested and separate.
The reopen wording is revised from “≳50,000 docs OR p95 > 200–500 ms” to the
measured brackets everywhere it appears as a live criterion (§4's table stays
the generic re-run rule; §5.8 carries the superseded wording as history).

#### 5.10.2 Keyword index numbers (P3b)

`bench/keyword_index_bench.py`, seed 42, 20 queries, top_k 10, correctness true
at all six sizes, 31.4 s wall — exhaustive p50/p95 vs index p50/p95 (build ms,
speedup p50/p95): 500 2.95/3.33 vs 0.164/0.246 (3.8; 18.0x/13.5x); 2 000
12.51/14.85 vs 0.752/3.046 (14.9; 16.6x/4.9x); 8 000 50.56/54.41 vs
4.487/22.676 (68.7; 11.3x/2.4x); 16 000 105.12/123.40 vs 11.148/142.532
(135.0; 9.4x/**0.9x**); 32 000 206.92/427.76 vs 58.461/60.693 (288.2;
3.5x/7.0x); 64 000 421.47/459.31 vs 138.302/223.705 (649.8; 3.0x/2.1x).

Honest limits: speedup shrinks with size on the synthetic dense vocabulary; the
**16 000 p95 anomaly** is real — one dense-posting-list query sorts a huge hit
set, so index p95 exceeds exhaustive p95 at that size (open item; candidate
follow-up: avoid the full hit-set sort for small top_k). Tie-break divergence
documented: undated ties break by stringified id asc in the index vs arrival
order in the keyword branch. The index is opt-in and not wired into the default
retrieval path; correctness is exact (`keyword_score` bit-for-bit, pinned by the
28 tests).
*(Superseded in part by §5.11: the top-k partial-selection optimization
(`5009b81`) eliminated the 16 000 p95 anomaly and re-measured all six sizes.
This section is kept as history; the re-measured record is §28.1 of the local
`docs/benchmark.md`. The "not wired into the default retrieval path" statement
is further superseded by §5.12: wired behind the explicit opt-in flag,
default off, parity proven.)*

### 5.11 Improvement pass: index top-k optimization and mutation harness fix (5009b81, 212dd24, 40bf988)

Two "Mejoremos" units landed after the product-scale wave: `5009b81`
(perf(keyword_index): partial-selection top-k — a threshold min-heap over
overlap counts plus `heapq.nsmallest` with a position tie-break reproducing
stable-sort order exactly — replaces the full hit-set sort in
`KeywordIndex.search`; full-sort path kept for `top_k=None` or
`top_k >= len(hits)`; public API/stdlib/opt-in unchanged; 6 new differential
test cases — 3 test functions, two seed-parameterized; `tests/test_keyword_index.py`
collects 34, 53 with `tests/test_packaging.py`), `212dd24` (fix(bench): the mutation
harness indexes only flippable ops — the no-op artifact that inflated the
survivor backlog, 4/22 and 17/88 generated candidates, is fixed; defensive
skip of unparse-equal mutants; 6 regression tests) and `40bf988`
(test(memory): candidate_store coverage for the private visibility rule and the
inclusive `until` boundary, killing `766:7` and the newly exposed real
`756:37`).

**Measured evidence** (seed 42; full before/after tables in the local
`docs/benchmark.md` §28): keyword index re-measured at all six sizes with
correctness **true** in both arms — the §5.10.2 **16 000 p95 anomaly is
eliminated** (index p95 2.025 ms vs exhaustive 115.60 ms at 16 000, speedup
57.1x p95); p50 speedup 60.5x at 500 docs rising to 81.6x at 8 000 and 65.8x at
64 000. Mutation re-measured exact: `context_builder` **12/12 = 1.0**
(Wilson95 [0.7575, 1.0], survivors []) and `candidate_store` **11/12 = 0.917**
(Wilson95 [0.6461, 0.9851]) — the single survivor `251:41` (cmp_flip,
`top_k <= 0` → `<` in `_search_list`) is a **documented genuine equivalent
mutant** (both forms return `[]` for 0/negative/None); a harness allowlist for
known-equivalent mutants remains an optional future step (not done).

**Supersession pointers:** §5.10.2's 16 000 p95 anomaly is resolved (§28.1 of
the local record); §5.6's T25 mutation scores (0.583/0.333) and the
intermediate 0.833/0.667 measured after `9ae3256` are history superseded by
these measurements — both sections are kept, not rewritten.

Honest limits: the residual 64 000 index p95 (101.860 ms, speedup 5.2x) is an
intermittent GC/allocation pause in the long-running bench process, not
algorithmic (3-run reproduction: one query 105 ms in one run, all ≤ 7.7 ms in
the other two; per-query cost ~6–8 ms, p50 7.0 ms); the index remains opt-in and
**not wired into the default retrieval path** *(superseded in part by §5.12:
still true by default — off — but now wired behind the explicit `keyword_index=True`
opt-in flag)*; the two bench arms are not symmetric by design; a mutation score
is still not a real-fault rate (§5.6's caveat stands). Suite state at HEAD
`40bf988`: **2486 passed, 186 subtests**, zero failures; sync check 6 OK;
corpus 79 / baseline 75 unchanged.

### 5.12 Keyword index opt-in integration (P7, `de8b26a`)

Commit `de8b26a` (`feat(retrieval): opt-in KeywordIndex ranking for the keyword
branch with byte-identical parity`) wires the exact keyword index into the
retrieval path **behind an explicit opt-in flag**:
`SmartRetrieval(keyword_index: bool = False)` and
`ContextRetrieval(keyword_index: bool = False)` (the facade forwards the flag
only to the `SmartRetrieval` it default-constructs). Default off = the shipped
path byte-for-byte unchanged; no settings-bridge keys, no env variables, no
persistence.

**Design contract.** When enabled, the keyword branch builds/reuses a
single-slot `KeywordIndex` over the eligible (post-scope) rows, keyed by pool
posting content and recomputed each search — a stale cache is not possible by
construction. The index supplies the `k_top`-th best overlap threshold via
partial selection (never a full sort); every output value and ordering key still
comes from the rows themselves (`keyword_score`, recency instant, invalidation
factor). The index declines to the untouched default loop for `k_top <= 0`,
invalidation factor outside `{0.0, 1.0}`, unimportable module, refused rows,
non-numeric score (same error), and fewer hits/selected candidates than `k_top`
(tail fill needs the whole pool).

**Measured evidence** (local record §29):

- Parity: new `tests/test_keyword_index_integration.py`, **15 differential
tests** — parity across `top_k`, scopes, invalidation, ties, dedup, abstention,
  explain, foreign scores, malformed rows, cache lifecycle, facade forwarding,
  and default-off PRESERVE; the `tests/test_keyword_index.py` hygiene pin
  rewritten to a sanctioned-reference set (the module and facade —
  `rhizoma_core.py` + facade after the Rhizoma rebrand) while
  the runtime default-path import check stays.
- Retrieval-level bench (`bench/keyword_index_bench.py --sizes 2000,8000,16000`,
  seed 42, 20 queries, top_k 10, correctness/equality true over all 20 queries
  at every size): ranking-only arm 2.20x/1.97x, 2.36x/2.10x, 2.29x/2.58x
  (p50/p95) at 2 000/8 000/16 000 docs; retrieval arm (includes the shared
candidate build + ranking) 13.95/16.45 → 12.74/16.08, 55.05/60.15 →
  47.76/51.74, 115.61/133.03 → 100.29/147.44 ms p50/p95; one-time pool index
  build 27.2/102.5/224.1 ms reported as `warmup_ms`.
- Suite state at HEAD `989e1d6` (re-baselined after the Rhizoma rebrand): **2546 passed, 197
  subtests**, zero failures; sync check 6 OK; the published record is now the **79-query run**
  (`bench/results/summary.json`, `run_benchmark.py --allow-long-run`, `generated_at
  2026-12-18T22:57:31+0100`), and the earlier 75-query record remains as history. One
  recorded error belongs to that run: `engram+pipeline` lost one conceptual query
  (`RemoteDisconnected: Remote end closed connection without response`) and is scored over
  78 queries; `throttling.total` 0, `degraded.total` 0, requests 489 (260 embed + 229
  rerank) at 10 rpm. Single run, not a paired improvement claim.

**Supersession pointers:** §5.10.2's and §5.11's "not wired into the default
retrieval path" statements remain true for the default (off by default, shipped
path unchanged) but are superseded here — the index is now wired behind the
explicit opt-in flag with parity proven. Both sections are kept, not rewritten.

**Honest limits:** the end-to-end speedup is diluted (~1.1x) by the shared
full-corpus candidate build the index does not replace inside `smart_search`;
the 16 000 retrieval p95 (0.90x) is run-to-run noise on the shared-build arm;
ranking p95 is consistently 2.1–2.6x; the bench loop disables cyclic GC during
the timed region (documented). No published figure moves and no recall claim is
made — this is a performance integration with byte-identical output, not a
quality change.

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
  a network probe). Its tests pass in the suite.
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
  non-guard config error such as a malformed `RHIZOMA_TIMEOUT` (legacy `JAI_CTX_TIMEOUT`) still raises from `SmartRetrieval`
  auto-selection — only the guard's own named error degrades to keyword). With all of them the full
  suite is green: **1543 passed, 186 subtests**. The self-improvement wave that followed
  (T24–T30, `e7a8209`…`626deaa`) is mapped in §5.6; the suite stands at **1628 passed, 186
  subtests** at its HEAD.

## 7. Where this leaves the suite

The audit's proposed division of responsibilities holds: the suite's orchestrator and memory
manager own what is kept; this library owns retrieval, ranking, context assembly and the light
memory-lifecycle pieces it shipped (manager, consolidation, reflection); the context builder packs
what the model receives. The four "build our own" recommendations from the audit are shipped
(S7, S6, S3-isolation, S8/S12–S15), the direct-reuse components were already shipped, and the
deferred items carry their measurements and reopen conditions rather than opinions.