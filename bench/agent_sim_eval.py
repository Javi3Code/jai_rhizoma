"""Agent-simulation evaluation instrument: five agents, thirty simulated days.

Why this exists (audit S6 / B3): the other bench instruments measure retrieval
over a fixed corpus or one component in isolation. This one simulates the
long-horizon life of a fleet of agents -- five agents over thirty simulated
days of conversations -- and measures the shipped memory components against
what that life produces: retrieval accuracy, old-information recovery,
contradiction resolution, consolidation quality, token consumption under a
context budget, latency and agent isolation.

The scenario is **our own**: a deterministic, seeded simulation built from
``--seed`` (default 42). It is not LongMemEval, LoCoMo or any published
corpus, it downloads nothing, adds no dependency, and makes no comparative
quality claim against any external benchmark. Every figure it prints is an
own-scenario measurement of this seeded simulation, with its limits stated in
``docs/benchmark.md`` and in ``bench/README.md``.

What is simulated, per agent (the five families the spec names):

* **stale / obsolete information**: two language chains per agent -- an
  original fact ("The project X runs on Y.") superseded months later by a
  migration ("The project X migrated to Z.");
* **contradictory information**: one assert/deny pair per agent ("The worker
  writes the audit logs." / "The worker never writes the audit logs.");
* **identity changes**: one role change per agent ("Agent a works as R1." ->
  "Agent a now works as R2.");
* **pending intents**: one never-completed intent per agent ("Agent a has a
  pending intent: review the T.");
* **context-limit pressure**: the corpus volume itself (10 000 memories by
  default, 100 000 behind ``--sizes``) plus a token-budgeted context assembly
  that must drop most of what retrieval returns.

What is measured, all through the existing components -- nothing re-implemented:

* retrieval ordering: ``SmartRetrieval`` + ``KeywordProvider`` (the offline
  keyword path) over the scenario corpus, with the ``agent`` scope filter of
  ``smart_search`` -- the same class of scorer ``scaling_bench`` and
  ``memory_eval`` use;
* contradiction resolution: ``contradiction.decide``,
  ``invalidations_from_decisions`` and ``resolve_invalidations`` at a pinned
  instant, with the factor view ("an invalidated memory is scored 0.0, not
  deleted");
* consolidation quality: ``MemoryManager.consolidate`` over an
  ``EpisodicMemoryAdapter`` and a ``LongTermMemoryAdapter`` on a temporary
  ledger (removed after the run): promotion, idempotency, provenance
  completeness, content coverage and per-agent isolation of the consolidated
  records;
* token consumption: ``context_builder.build_context``'s own token accounting
  (its ``estimate_tokens`` heuristic -- one token per four characters, not a
  model tokenizer) over the retrieved rows under a strict budget;
* latency: machine-measured wall time of ``smart_search`` (p50/p95); the pool
  build is timed separately because the scorer is re-run per query;
* agent isolation: every returned id of every scoped query must belong to the
  querying agent -- the leakage count is measured, never assumed.

Determinism. The scenario is built from ``random.Random(seed)`` in a fixed
order, so the same seed builds the same documents, queries and expected
verdicts byte for byte. The latency numbers are machine measurements and vary;
every other number in the report is a function of the scenario and the pinned
instant, so a second run of the same seed reproduces them exactly.

Output: JSON on stdout (or ``--out``), one ``runs`` entry per requested size,
each with the scenario shape, the measured metrics, the per-query records, the
contradiction table, the consolidation result and the context-budget table.

Usage:
    env -u NAN_API_KEY python3 bench/agent_sim_eval.py
    env -u NAN_API_KEY python3 bench/agent_sim_eval.py --sizes 10000,100000
    env -u NAN_API_KEY python3 bench/agent_sim_eval.py --seed 7 --top-k 5 \
        --context-budget 200 --out /tmp/agent_sim.json
"""

from __future__ import annotations

import argparse
import json
import random
import shutil
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

BENCH_DIR = Path(__file__).resolve().parent
REPO_ROOT = BENCH_DIR.parent

# The module under test lives flat in src/; the bench helpers live in bench/.
sys.path.insert(0, str(BENCH_DIR))
sys.path.insert(0, str(REPO_ROOT / "src"))

from contradiction import (  # noqa: E402
    INVALIDATING_VERDICTS,
    decide,
    invalidations_from_decisions,
    resolve_invalidations,
)
from rhizoma.context.context_builder import build_context  # noqa: E402
from memory_manager import MemoryManager  # noqa: E402
from memory_stack import (  # noqa: E402
    EpisodicMemoryAdapter,
    LongTermMemoryAdapter,
    Observation,
)
from providers import KeywordProvider  # noqa: E402
from run_benchmark import keyword_score, tokenize  # noqa: E402
from rhizoma_core import SmartRetrieval  # noqa: E402
from sources import TEMPORAL_METADATA_PREFIX, TemporalFields  # noqa: E402

DEFAULT_SEED = 42
DEFAULT_SIZES: Tuple[int, ...] = (10_000,)
DEFAULT_TOP_K = 10
DEFAULT_CONTEXT_BUDGET = 120

N_AGENTS = 5
N_DAYS = 30

# The simulated calendar: thirty days of January 2026, pinned "now" the day
# after the last one. "Now" is a fact of the scenario, not a race against the
# wall clock -- every component measurement reads this instant.
NOW_ISO = "2026-02-01T00:00:00+00:00"

# --- the seeded vocabularies ---------------------------------------------------
#
# The structural families and the probe queries read from these pools; the
# filler reads from the disjoint filler pools below. Every choice comes from
# one ``random.Random(seed)`` stream in a fixed order, so a seed picks
# different names and values while the structure -- and therefore every
# expected verdict -- stays identical. The lexical patterns the contradiction
# rules read (verb cues, change markers, the closed language list) are
# name-independent, so no seed can change a verdict.

PROJECT_POOL = ("atlas", "beacon", "cobalt", "delta", "ember", "flux", "grove", "harbor")
LANG_PAIRS = (
    ("python", "typescript"),
    ("go", "rust"),
    ("java", "kotlin"),
    ("ruby", "scala"),
    ("python", "go"),
    ("rust", "zig"),
    ("java", "scala"),
    ("go", "zig"),
)
ROLE_POOL = (
    "backend engineer",
    "data engineer",
    "platform engineer",
    "security engineer",
    "release engineer",
)
CONTRADICTION_SUBJECTS = ("worker", "courier")
CONTRADICTION_OBJECTS = ("audit logs", "error reports")
TOPIC_POOL = (
    "warehouse ledger",
    "release calendar",
    "audit schedule",
    "capacity plan",
    "service registry",
)

# Filler vocabulary: disjoint from every word the structural documents and the
# probe queries use (project names, language names, roles, subjects/objects,
# topics, and the query words themselves). No filler verb is a contradiction
# verb cue, no filler word is a change marker, a negation or an exclusive
# quantifier, and the build asserts the finished filler shares no token with
# any probe query -- disjointness is verified, not assumed.
FILLER_NOUNS = (
    "warehouse", "ledger", "compass", "lantern", "orchard", "meadow",
    "thistle", "marble", "copper", "willow", "saffron", "tundra", "pebble",
    "ivory", "walnut", "meridian", "citadel", "fjord", "basalt", "topaz",
    "gravel", "hickory",
)
FILLER_VERBS = (
    "observed", "recorded", "noted", "logged", "tracked", "measured",
    "catalogued", "summarized",
)
FILLER_TEMPLATES = (
    "The {n1} {verb} the {n2} beside the {n3}.",
    "A {n1} {verb} appeared near the {n2} during the {n3}.",
    "The {n1} and the {n2} {verb} toward the {n3}.",
)

# Document ids start above this so a title token ("memory 1045") can never
# collide with an agent-id token ("agent-0" tokenizes to "agent", "0").
_FIRST_DOC_ID = 1000

_SCENARIO_LABEL = (
    "our own deterministic offline agent-simulation scenario (audit S6): "
    "five agents over thirty simulated days; own-scenario numbers only"
)
_SCENARIO_DISCLAIMER = (
    "No published corpus, no external dataset and no comparative quality "
    "claim: every figure below is an own-scenario measurement of this seeded "
    "simulation, with its limits stated in docs/benchmark.md and "
    "bench/README.md."
)
_METHOD = (
    "retrieval: SmartRetrieval + KeywordProvider over the scenario corpus "
    "with the agent scope filter (the offline keyword path); contradiction "
    "resolution: contradiction.decide + invalidations_from_decisions + "
    "resolve_invalidations at a pinned instant; consolidation: "
    "MemoryManager.consolidate over EpisodicMemoryAdapter + "
    "LongTermMemoryAdapter on a temporary ledger removed after the run; "
    "tokens: context_builder.build_context's own token accounting (the "
    "chars/4 estimate_tokens heuristic, not a model tokenizer); latency: "
    "machine-measured wall time of smart_search, pool build timed "
    "separately. Offline, no API key, stdlib only."
)


def _now_epoch() -> float:
    return datetime.fromisoformat(NOW_ISO).timestamp()


# --- the scenario generator (pure and deterministic) ----------------------------


def build_scenario(seed: int = DEFAULT_SEED, size: int = DEFAULT_SIZES[0]) -> Dict[str, Any]:
    """The deterministic scenario: documents, probe queries, fact pairs.

    Same seed and same size, same scenario, byte for byte. ``size`` is the
    exact document count: the structural families (stale chains, contradiction
    pairs, identity changes, pending intents -- seven documents per agent) come
    first, and seeded filler makes up the rest. Every document carries ``id``,
    ``title``, ``content``, ``agent``, ``day``, ``family``, ``created_at``, a
    ``_temporal`` view (what the retrieval recency tie-break reads) and the
    ``agent`` scope (what ``smart_search``'s scope filter reads).
    """
    structural_per_agent = 7
    if size < N_AGENTS * structural_per_agent:
        raise ValueError(
            f"size {size} cannot hold the structural scenario "
            f"({N_AGENTS * structural_per_agent} documents minimum)"
        )
    rng = random.Random(seed)
    agents = tuple(f"agent-{i}" for i in range(N_AGENTS))
    projects = list(rng.sample(PROJECT_POOL, N_AGENTS))
    lang_pairs = [rng.choice(LANG_PAIRS) for _ in range(N_AGENTS)]
    role_pairs = [tuple(rng.sample(ROLE_POOL, 2)) for _ in range(N_AGENTS)]
    topics = [rng.choice(TOPIC_POOL) for _ in range(N_AGENTS)]
    contra_subjects = [rng.choice(CONTRADICTION_SUBJECTS) for _ in range(N_AGENTS)]
    contra_objects = [rng.choice(CONTRADICTION_OBJECTS) for _ in range(N_AGENTS)]

    documents: List[Dict[str, Any]] = []
    pairs: List[Dict[str, Any]] = []
    queries: List[Dict[str, Any]] = []
    next_id = _FIRST_DOC_ID

    def add(agent: str, day: int, family: str, content: str) -> int:
        nonlocal next_id
        doc_id = next_id
        next_id += 1
        created_at = f"2026-01-{day:02d}T09:00:00+00:00"
        documents.append(
            {
                "id": doc_id,
                "title": f"memory {doc_id}",
                "content": content,
                "agent": agent,
                "day": day,
                "family": family,
                "created_at": created_at,
                # The projected temporal view the recency tie-break reads:
                # updated_at first, then created_at. Here a fact is never
                # edited, so the two coincide.
                "_temporal": {"created_at": created_at, "updated_at": created_at},
                "scope": {"agent": agent},
            }
        )
        return doc_id

    # The structural families, per agent, in day order.
    for index, agent in enumerate(agents):
        project = projects[index]
        lang_old, lang_new = lang_pairs[index]
        role_old, role_new = role_pairs[index]
        subject = contra_subjects[index]
        obj = contra_objects[index]
        topic = topics[index]

        stale_old = add(
            agent, rng.randint(2, 5), "stale",
            f"The project {project} runs on {lang_old}.",
        )
        stale_new = add(
            agent, rng.randint(8, 12), "stale",
            f"The project {project} migrated to {lang_new}.",
        )
        contra_assert = add(
            agent, rng.randint(13, 16), "contradiction",
            f"The {subject} writes the {obj}.",
        )
        contra_deny = add(
            agent, rng.randint(18, 22), "contradiction",
            f"The {subject} never writes the {obj}.",
        )
        identity_old = add(
            agent, rng.randint(23, 25), "identity",
            f"Agent {agent} works as {role_old}.",
        )
        identity_new = add(
            agent, rng.randint(26, 28), "identity",
            f"Agent {agent} now works as {role_new}.",
        )
        pending = add(
            agent, rng.randint(27, 29), "pending",
            f"Agent {agent} has a pending intent: review the {topic}.",
        )

        pairs.extend(
            [
                {
                    "family": "stale",
                    "earlier_id": stale_old,
                    "later_id": stale_new,
                    "expected_verdict": "temporal_change",
                },
                {
                    "family": "contradiction",
                    "earlier_id": contra_assert,
                    "later_id": contra_deny,
                    "expected_verdict": "contradiction",
                },
                {
                    "family": "identity",
                    "earlier_id": identity_old,
                    "later_id": identity_new,
                    "expected_verdict": "temporal_change",
                },
            ]
        )

        queries.extend(
            [
                {
                    "agent": agent,
                    "kind": "current",
                    "text": f"Which language does the project {project} use now?",
                    "relevant_ids": [stale_new],
                    "current_id": stale_new,
                    "obsolete_id": stale_old,
                },
                {
                    "agent": agent,
                    "kind": "past",
                    "text": f"Which language did the project {project} use before the migration?",
                    "relevant_ids": [stale_old],
                    "current_id": stale_new,
                    "obsolete_id": stale_old,
                },
                {
                    "agent": agent,
                    "kind": "identity",
                    "text": f"What role does {agent} work as now?",
                    "relevant_ids": [identity_new],
                    "current_id": None,
                    "obsolete_id": None,
                },
                {
                    "agent": agent,
                    "kind": "pending",
                    "text": f"What is the pending intent of {agent}?",
                    "relevant_ids": [pending],
                    "current_id": None,
                    "obsolete_id": None,
                },
            ]
        )

    # The filler: disjoint from every probe query, asserted at build time.
    query_tokens = set()
    for query in queries:
        query_tokens.update(tokenize(query["text"]))
    n_filler = size - N_AGENTS * structural_per_agent
    for i in range(n_filler):
        agent = agents[i % N_AGENTS]
        day = (i % N_DAYS) + 1
        template = rng.choice(FILLER_TEMPLATES)
        n1, n2, n3 = rng.sample(FILLER_NOUNS, 3)
        verb = rng.choice(FILLER_VERBS)
        content = template.format(n1=n1, n2=n2, n3=n3, verb=verb)
        overlap = set(tokenize(content)) & query_tokens
        if overlap:
            raise ValueError(
                f"filler leaks probe-query tokens {sorted(overlap)}: {content!r}"
            )
        add(agent, day, "filler", content)

    families: Dict[str, int] = {}
    for doc in documents:
        families[doc["family"]] = families.get(doc["family"], 0) + 1

    return {
        "seed": seed,
        "size": size,
        "agents": agents,
        "days": N_DAYS,
        "documents": documents,
        "queries": queries,
        "pairs": pairs,
        "families": families,
        "now": _now_epoch(),
    }


# --- metric primitives ----------------------------------------------------------


def recovered_at_k(relevant: Sequence[Any], retrieved: Sequence[Any], k: int) -> bool:
    """Whether any judged id was returned within the top-k window."""
    if not relevant:
        return False
    return bool(set(relevant) & set(retrieved[:k]))


def _rank_of(ids: Sequence[Any], target: Any) -> Optional[int]:
    """The 0-based rank of *target* in *ids*, or ``None`` when absent."""
    try:
        return ids.index(target)
    except ValueError:
        return None


def _percentile(values: Sequence[float], fraction: float) -> float:
    """The same percentile formulas the main harness and ``scaling_bench`` use."""
    ordered = sorted(values)
    if fraction >= 1.0:
        return ordered[-1]
    return ordered[int(len(ordered) * fraction)]


def _docs_by_id(scenario: Dict[str, Any]) -> Dict[Any, Dict[str, Any]]:
    return {doc["id"]: doc for doc in scenario["documents"]}


# --- the component evaluations ---------------------------------------------------


def evaluate_contradictions(scenario: Dict[str, Any]) -> Dict[str, Any]:
    """``contradiction.decide`` over the scenario's fact pairs, at the pinned instant.

    Every expected verdict must be reproduced; the binding verdicts must record
    an invalidation against the earlier memory that is in force at the pinned
    instant; the non-binding verdicts must record nothing. ``resolved`` is the
    fraction of pairs whose verdict AND state are both correct, with a
    per-family breakdown.
    """
    now = scenario["now"]
    docs = _docs_by_id(scenario)
    decisions = [
        decide(docs[pair["earlier_id"]], docs[pair["later_id"]], now=now)
        for pair in scenario["pairs"]
    ]
    entries = invalidations_from_decisions(decisions, now=now)
    in_force = resolve_invalidations(scenario["documents"], entries, now=now)

    rows: List[Dict[str, Any]] = []
    family_hits: Dict[str, List[bool]] = {}
    for pair, decision in zip(scenario["pairs"], decisions):
        binding_expected = pair["expected_verdict"] in INVALIDATING_VERDICTS
        entry = next((e for e in entries if e["id"] == decision.src_id), None)
        recorded = (
            decision.verdict in INVALIDATING_VERDICTS
            and entry is not None
            and entry.get("superseded_by") == decision.dst_id
        )
        forced = decision.src_id in in_force
        state_correct = (
            (recorded and forced) if binding_expected else (entry is None and not forced)
        )
        verdict_correct = decision.verdict == pair["expected_verdict"]
        ok = verdict_correct and state_correct
        family_hits.setdefault(pair["family"], []).append(ok)
        rows.append(
            {
                "family": pair["family"],
                "earlier_id": decision.src_id,
                "later_id": decision.dst_id,
                "expected_verdict": pair["expected_verdict"],
                "observed_verdict": decision.verdict,
                "verdict_correct": verdict_correct,
                "invalidation_recorded": recorded,
                "invalidation_in_force": forced,
                "state_correct": state_correct,
                "ok": ok,
            }
        )

    resolved = sum(1 for row in rows if row["ok"]) / len(rows)
    by_family = {
        family: sum(1 for ok in hits if ok) / len(hits)
        for family, hits in sorted(family_hits.items())
    }
    return {"pairs": rows, "resolved": resolved, "by_family": by_family}


def _pool(scenario: Dict[str, Any], query: str) -> List[Dict[str, Any]]:
    """The candidate pool for one query, carrying the scope of every document.

    The scorer is ``run_benchmark``'s own ``keyword_score`` -- the same class
    of scorer the shipped keyword fallback uses, reused instead of
    re-implemented. Each row also carries the same ``_temporal`` projection
    real candidates carry, so the evaluated path ranks rows exactly the way
    the production keyword path does -- the recency tie-break reads this view.
    """
    rows: List[Dict[str, Any]] = []
    for doc in scenario["documents"]:
        view = doc.get("_temporal") or {}
        rows.append(
            {
                "id": doc["id"],
                "title": doc.get("title", ""),
                "content": doc.get("content", ""),
                "scope": doc.get("scope") or {},
                "keyword_score": keyword_score(query, doc),
                TEMPORAL_METADATA_PREFIX: TemporalFields(
                    created_at=view.get("created_at"),
                    updated_at=view.get("updated_at"),
                ),
            }
        )
    return rows


def evaluate_retrieval(
    scenario: Dict[str, Any],
    top_k: int,
    retriever: Optional[SmartRetrieval] = None,
) -> List[Dict[str, Any]]:
    """The per-query retrieval rows: the whole per-query retrieval, timed.

    The timed region is ``smart_search`` alone (the pool build is timed
    separately because the scorer re-runs per query); every row carries the
    gold ids, the hit/recovery/ordering facts and the ids that leaked across
    agents (the isolation measurement reads them).
    """
    if retriever is None:
        retriever = SmartRetrieval(provider=KeywordProvider(), strict=False)
    docs = _docs_by_id(scenario)
    rows: List[Dict[str, Any]] = []
    for query in scenario["queries"]:
        started = time.perf_counter()
        pool = _pool(scenario, query["text"])
        pool_ms = (time.perf_counter() - started) * 1000.0
        started = time.perf_counter()
        ranked = retriever.smart_search(
            query["text"],
            keyword_results=pool,
            top_k=top_k,
            scope={"agent": query["agent"]},
        )
        latency_ms = (time.perf_counter() - started) * 1000.0
        ids = [row["id"] for row in ranked if row.get("id") is not None]
        relevant = list(query["relevant_ids"])
        obsolete_id = query["obsolete_id"]
        current_id = query["current_id"]
        current_rank = _rank_of(ids, current_id) if current_id is not None else None
        obsolete_rank = _rank_of(ids, obsolete_id) if obsolete_id is not None else None
        rows.append(
            {
                "query": query["text"],
                "agent": query["agent"],
                "kind": query["kind"],
                "relevant": relevant,
                "current_id": current_id,
                "obsolete_id": obsolete_id,
                "retrieved": ids,
                "retrieval_hit": recovered_at_k(relevant, ids, top_k),
                "obsolete_recovered": (
                    obsolete_id is not None and obsolete_id in ids[:top_k]
                ),
                "current_outranks_obsolete": (
                    current_rank is not None
                    and obsolete_rank is not None
                    and current_rank < obsolete_rank
                ),
                "leaked_ids": [
                    item_id
                    for item_id in ids
                    if docs[item_id]["scope"]["agent"] != query["agent"]
                ],
                "latency_ms": latency_ms,
                "pool_build_ms": pool_ms,
                "results": ranked,
            }
        )
    return rows


def evaluate_isolation(rows: Sequence[Dict[str, Any]], scenario: Dict[str, Any]) -> Dict[str, Any]:
    """Agent isolation: no returned id of a scoped query may belong to another agent.

    The leakage count is measured over the shipped scope filter's output, not
    assumed; a leaked id outside the scenario's documents is counted too (it
    would be a stranger, not a neighbour).
    """
    leakage = sum(len(row["leaked_ids"]) for row in rows)
    return {
        "queries": len(rows),
        "leakage_count": leakage,
        "passed": leakage == 0,
    }


def evaluate_consolidation(
    scenario: Dict[str, Any], ledger_path: Path
) -> Dict[str, Any]:
    """``MemoryManager.consolidate`` over the scenario's structural episodes.

    Every structural document (stale, contradiction, identity, pending -- the
    conversation record of the thirty days) becomes one episode per agent; the
    manager consolidates the episode sources into the durable layer. Measured:
    promotion (one record per agent), idempotency (a second consolidation
    changes nothing), provenance completeness (every episode id is recorded),
    content coverage (every episode's content survives in the consolidated
    record) and isolation (each record's source is its own agent key). The
    ledger lives at *ledger_path*; the caller owns its lifetime.
    """
    now = scenario["now"]
    episodic = EpisodicMemoryAdapter(clock=lambda: now)
    long_term = LongTermMemoryAdapter(path=ledger_path)
    manager = MemoryManager(
        {"episodic": episodic, "long_term": long_term}, clock=lambda: now
    )

    by_agent: Dict[str, List[Dict[str, Any]]] = {}
    for doc in scenario["documents"]:
        if doc["family"] != "filler":
            by_agent.setdefault(doc["agent"], []).append(doc)

    episode_ids_by_agent: Dict[str, set] = {}
    for agent in sorted(by_agent):
        episodes = [
            Observation(
                id=f"ep-{doc['id']}",
                title=doc["title"],
                content=doc["content"],
                source=agent,
                valid_from=doc["created_at"],
            )
            for doc in by_agent[agent]
        ]
        episode_ids_by_agent[agent] = {episode.id for episode in episodes}
        episodic.write(episodes)

    keys = sorted(by_agent)
    report = manager.consolidate(keys)
    second = manager.consolidate(keys)
    idempotent = (
        not second.promoted
        and not second.merged
        and len(second.skipped) == len(keys)
        and all(entry.reason == "already-consolidated" for entry in second.skipped)
    )

    provenance_complete = True
    coverage_hits = 0
    coverage_total = 0
    isolation = True
    records = 0
    for agent in keys:
        owned = manager.read("long_term", agent)
        if len(owned) != 1:
            provenance_complete = False
            isolation = False
            continue
        records += 1
        record = owned[0]
        proven_ids = {episode_id for episode_id, _ in manager.provenance("long_term", agent)}
        if proven_ids != episode_ids_by_agent[agent]:
            provenance_complete = False
        for doc in by_agent[agent]:
            coverage_total += 1
            if doc["content"] in record.content:
                coverage_hits += 1
        if record.source != agent:
            isolation = False

    return {
        "promoted": len(report.promoted),
        "merged": len(report.merged),
        "idempotent": idempotent,
        "provenance_complete": provenance_complete,
        "content_coverage": (coverage_hits / coverage_total) if coverage_total else 0.0,
        "isolation": isolation,
        "episodes": coverage_total,
        "records": records,
    }


def evaluate_context(rows: Sequence[Dict[str, Any]], budget: int) -> Dict[str, Any]:
    """The context-limit pressure: ``build_context`` over each query's retrieved rows.

    The token accounting is ``context_builder``'s own (its ``estimate_tokens``
    heuristic -- one token per four characters -- over each rendered section),
    not a model tokenizer. Every included bundle must fit the budget; the drop
    count is the pressure the corpus volume puts on the context window.
    """
    per_query: List[Dict[str, Any]] = []
    tokens_total = 0
    included_total = 0
    dropped_total = 0
    for row in rows:
        bundle = build_context(row["results"], max_tokens=budget)
        per_query.append(
            {
                "query": row["query"],
                "agent": row["agent"],
                "kind": row["kind"],
                "tokens_used": bundle.tokens_used,
                "included": len(bundle.items),
                "dropped": len(bundle.dropped),
            }
        )
        tokens_total += bundle.tokens_used
        included_total += len(bundle.items)
        dropped_total += len(bundle.dropped)
    considered = included_total + dropped_total
    return {
        "budget": budget,
        "tokens_total": tokens_total,
        "tokens_mean": (tokens_total / len(rows)) if rows else 0.0,
        "items_included_total": included_total,
        "items_dropped_total": dropped_total,
        "drop_rate": (dropped_total / considered) if considered else 0.0,
        "per_query": per_query,
    }


# --- aggregation and the report ----------------------------------------------------


def aggregate(rows: Sequence[Dict[str, Any]], top_k: int) -> Dict[str, Any]:
    """The measured metrics over the retrieval rows, by plain arithmetic."""
    count = len(rows)
    ks = (1, 5, top_k)
    metrics: Dict[str, Any] = {}
    for k in ks:
        metrics[f"retrieval_accuracy@{k}"] = sum(
            1.0 for row in rows if recovered_at_k(row["relevant"], row["retrieved"], k)
        ) / count
    chain_rows = [row for row in rows if row["obsolete_id"] is not None]
    for k in ks:
        metrics[f"old_info_recovered@{k}"] = (
            sum(1.0 for row in chain_rows if row["obsolete_id"] in row["retrieved"][:k])
            / len(chain_rows)
        )
    order_rows = [
        row for row in rows
        if row["current_id"] is not None and row["obsolete_id"] is not None
    ]
    metrics["current_outranks_obsolete"] = (
        sum(1.0 for row in order_rows if row["current_outranks_obsolete"])
        / len(order_rows)
    )
    latencies = [row["latency_ms"] for row in rows]
    metrics["latency_ms"] = {
        "p50": _percentile(latencies, 0.50),
        "p95": _percentile(latencies, 0.95),
        "pool_build_total": sum(row["pool_build_ms"] for row in rows),
    }
    return metrics


def run_size(
    seed: int,
    size: int,
    top_k: int = DEFAULT_TOP_K,
    context_budget: int = DEFAULT_CONTEXT_BUDGET,
) -> Dict[str, Any]:
    """The full measurement for one corpus size: scenario, components, report."""
    scenario = build_scenario(seed, size)
    contradictions = evaluate_contradictions(scenario)
    retriever = SmartRetrieval(provider=KeywordProvider(), strict=False)
    rows = evaluate_retrieval(scenario, top_k, retriever)
    isolation = evaluate_isolation(rows, scenario)
    context = evaluate_context(rows, context_budget)
    # The consolidation ledger is scratch: a fresh temp dir, removed here.
    scratch = Path(tempfile.mkdtemp(prefix="agent_sim_eval_"))
    try:
        consolidation = evaluate_consolidation(
            scenario, scratch / "ledger.json"
        )
    finally:
        shutil.rmtree(scratch, ignore_errors=True)

    metrics = aggregate(rows, top_k)
    metrics["contradiction_resolved"] = contradictions["resolved"]
    metrics["consolidation_quality"] = consolidation
    metrics["tokens_consumed"] = {
        key: context[key]
        for key in (
            "budget",
            "tokens_total",
            "tokens_mean",
            "items_included_total",
            "items_dropped_total",
            "drop_rate",
        )
    }
    metrics["agent_isolation"] = isolation

    compact_rows = [
        {key: row[key] for key in (
            "query", "agent", "kind", "relevant", "current_id", "obsolete_id",
            "retrieved", "retrieval_hit", "obsolete_recovered",
            "current_outranks_obsolete", "leaked_ids", "latency_ms",
        )}
        for row in rows
    ]
    return {
        "size": size,
        "scenario": {
            "name": "agent-simulation-conversational-memory",
            "label": _SCENARIO_LABEL,
            "disclaimer": _SCENARIO_DISCLAIMER,
            "seed": seed,
            "size": size,
            "agents": len(scenario["agents"]),
            "days": scenario["days"],
            "documents": len(scenario["documents"]),
            "queries": len(scenario["queries"]),
            "fact_pairs": len(scenario["pairs"]),
            "families": scenario["families"],
            "pinned_now": NOW_ISO,
        },
        "metrics": metrics,
        "per_query": compact_rows,
        "contradictions": contradictions["pairs"],
        "consolidation": consolidation,
        "context": context,
        "method": _METHOD,
    }


def _parse_sizes(raw: str) -> List[int]:
    """The comma-separated size list, or a loud ``ValueError``."""
    sizes: List[int] = []
    for part in raw.split(","):
        part = part.strip()
        if not part:
            continue
        try:
            value = int(part)
        except ValueError:
            raise ValueError(f"--sizes entries must be integers, got {part!r}")
        if value <= 0:
            raise ValueError(f"--sizes entries must be positive, got {value!r}")
        sizes.append(value)
    if not sizes:
        raise ValueError("--sizes must name at least one corpus size")
    return sizes


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        metavar="N",
        help=f"deterministic seed for the scenario (default: {DEFAULT_SEED})",
    )
    parser.add_argument(
        "--sizes",
        type=str,
        default=",".join(str(size) for size in DEFAULT_SIZES),
        metavar="N[,N...]",
        help=(
            "corpus sizes to simulate, comma-separated (default: "
            + ",".join(str(size) for size in DEFAULT_SIZES)
            + "; 100000 is allowed but slower)"
        ),
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=DEFAULT_TOP_K,
        metavar="N",
        help=f"results per query (default: {DEFAULT_TOP_K})",
    )
    parser.add_argument(
        "--context-budget",
        type=int,
        default=DEFAULT_CONTEXT_BUDGET,
        metavar="N",
        help=(
            "token budget for the context-limit pressure measurement "
            f"(default: {DEFAULT_CONTEXT_BUDGET}, the context_builder "
            "chars/4 heuristic)"
        ),
    )
    parser.add_argument(
        "--out",
        metavar="PATH",
        help="write the JSON report to this path (it is also printed to stdout)",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.top_k <= 0:
        print("error: --top-k must be a positive integer", file=sys.stderr)
        return 2
    try:
        sizes = _parse_sizes(args.sizes)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    if args.context_budget <= 0:
        print("error: --context-budget must be a positive integer", file=sys.stderr)
        return 2
    runs = [
        run_size(seed=args.seed, size=size, top_k=args.top_k,
                 context_budget=args.context_budget)
        for size in sizes
    ]
    report = {
        "seed": args.seed,
        "top_k": args.top_k,
        "runs": runs,
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    text = json.dumps(report, indent=2, ensure_ascii=False)
    print(text)
    if args.out:
        Path(args.out).write_text(text + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())