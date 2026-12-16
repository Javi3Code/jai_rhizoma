"""Long-horizon conversational memory evaluation: our own LongMemEval-inspired scenario.

Why this exists (audit S17, decision D1): S17 asks for a way to evaluate whether
an agent actually remembers earlier conversations over time. LongMemEval is the
reference idea, but it is an external dataset with its own published scores. This
tool builds **our own** scenario instead: a deterministic, seeded, multi-session
conversation timeline in which facts appear, get updated, contradicted,
superseded and expire across sessions, and it measures the repository's own
components against it. It is not LongMemEval, downloads nothing, adds no
dependency, and makes no comparative percentage claim against LongMemEval,
LoCoMo or any other benchmark (S18).

What is evaluated, all through the existing components -- nothing re-implemented:

* retrieval ordering: ``SmartRetrieval`` + ``KeywordProvider`` (the offline
  keyword path, exactly as ``scaling_bench.py`` builds it), over the scenario
  corpus, with the scope filter of ``smart_search``;
* contradiction and invalidation: ``contradiction.decide``,
  ``invalidations_from_decisions`` and ``resolve_invalidations`` at a pinned
  instant, with the factor view ("an invalidated memory is scored 0.0, not
  deleted");
* supersede edges: ``memory_graph.MemoryGraph`` -- one in-memory sidecar, the
  recorded ``supersedes``/``contradicts`` edges expanded back to their targets;
* temporal relevance: ``memory.MemoryFactors`` with an injected clock at the
  pinned instant, checking the current fact outranks its obsolete predecessor.

Determinism. The scenario is built from ``--seed`` (default 42): the same seed
builds the same documents, the same queries and the same expected verdicts. The
latency numbers are machine measurements and vary; every other number in the
report is a function of the scenario and the pinned instant, so a second run of
the same seed reproduces them exactly.

The scenario shape. Six sessions over 2026-01-06..2026-06-30, twenty-two
documents, four language-chain fact families (each an obsolete fact superseded by
a migrated one), plus one contradiction pair, one duplicate pair, one
complementary pair and one unknown pair -- the five verdicts of the closed
vocabulary -- and neutral filler notes, one of them expired. Four queries ask
for the current language of each chain project.

Output: JSON on stdout (or ``--out``), with the measured metrics --
``current_fact_hit@k``, ``obsolete_recovered@k`` (lower is better),
``conflict_resolved``, ``missed``, ``tokens_consumed`` (the documented stdlib
whitespace-split estimate, imported from ``run_benchmark``), p50/p95 latency and
the corpus/session counts -- plus the per-query records, the conflict table, the
temporal table and the graph expansion result.

Usage:
    env -u NAN_API_KEY python3 bench/memory_eval.py
    env -u NAN_API_KEY python3 bench/memory_eval.py --seed 7 --top-k 5
    env -u NAN_API_KEY python3 bench/memory_eval.py --out /tmp/memory_eval.json
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

BENCH_DIR = Path(__file__).resolve().parent
REPO_ROOT = BENCH_DIR.parent

# The module under test lives flat in src/; the bench helpers live in bench/.
sys.path.insert(0, str(BENCH_DIR))
sys.path.insert(0, str(REPO_ROOT / "src"))

from contradiction import (  # noqa: E402
    INVALIDATING_VERDICTS,
    RELATION_FOR_VERDICT,
    decide,
    invalidations_from_decisions,
    resolve_invalidations,
)
from memory import MemoryFactors  # noqa: E402
from memory_graph import RELATION_KINDS, MemoryGraph  # noqa: E402
from providers import KeywordProvider  # noqa: E402
from run_benchmark import estimate_tokens, keyword_score  # noqa: E402
from smart_retrieval import SmartRetrieval  # noqa: E402
from sources import TEMPORAL_METADATA_PREFIX, TemporalFields  # noqa: E402

DEFAULT_SEED = 42
DEFAULT_TOP_K = 10

# --- the scenario's fixed shape ------------------------------------------------

# Six sessions over roughly six months: a long horizon without a long corpus.
SESSION_DATES: Tuple[str, ...] = (
    "2026-01-06",
    "2026-02-10",
    "2026-03-17",
    "2026-04-21",
    "2026-05-26",
    "2026-06-30",
)

# The pinned instant every component measurement reads: "now" is a fact of the
# scenario, not a race against the wall clock.
NOW_ISO = "2026-07-15T00:00:00+00:00"

# Seeded vocabularies. Every choice below comes from one ``random.Random(seed)``
# stream in a fixed order, so a seed picks different names and values while the
# structure -- and therefore every expected verdict -- stays identical. The
# lexical patterns the contradiction rules read (verb cues, change markers, the
# closed language list) are name-independent, so no seed can change a verdict.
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
CONTRADICTION_SUBJECTS = ("worker", "agent")
CONTRADICTION_OBJECTS = ("audit logs", "error reports")
DUPLICATE_SUBJECTS = ("gateway", "proxy")
DUPLICATE_OBJECTS = ("metrics feed", "health probe")
COMPLEMENT_SUBJECTS = ("scheduler", "notifier", "messenger")
UNKNOWN_OBJECTS = (
    ("session sweep", "user sweep"),
    ("session tokens", "user profiles"),
)

# Neutral notes: long-horizon texture, no predicate the rules would read and no
# token shared with the queries, so they never disturb the measured rankings.
FILLER_NOTES = (
    "The infra team updated the runbook on Friday.",
    "The ops channel reported a slow deploy window.",
    "The docs team merged the quickstart rewrite.",
    "The security review closed with no findings.",
    "The budget note listed the quarterly totals.",
    "The release note thanked the whole team.",
)

# One filler note carries an expiry window in the past: the scenario states the
# fact, and the scope filter of ``smart_search`` is the component that reads it.
EXPIRED_NOTE_SCOPE = {"expires_at": "2026-06-01T00:00:00+00:00"}

_SCENARIO_LABEL = (
    "our own deterministic offline long-horizon conversational memory scenario, "
    "inspired by LongMemEval (S17); it is not LongMemEval"
)
_SCENARIO_DISCLAIMER = (
    "No external dataset, no new dependency, and no comparative percentage claim "
    "against LongMemEval, LoCoMo or any other benchmark (S18). The numbers below "
    "are our own measurements of this scenario's components."
)
_METHOD = (
    "retrieval: SmartRetrieval + KeywordProvider over the scenario corpus (the "
    "offline keyword path); contradiction/invalidation: contradiction.decide + "
    "invalidations_from_decisions + resolve_invalidations at a pinned instant; "
    "supersede edges: memory_graph.MemoryGraph (in memory); temporal relevance: "
    "memory.MemoryFactors with an injected clock; tokens: the documented stdlib "
    "whitespace-split estimate from run_benchmark. Offline, no API key, stdlib only."
)


def _now_epoch() -> float:
    return datetime.fromisoformat(NOW_ISO).timestamp()


def _iso_of(epoch: Any) -> Any:
    """A decision's epoch instant back as an ISO string, or ``None``."""
    if epoch is None:
        return None
    return datetime.fromtimestamp(float(epoch), tz=timezone.utc).isoformat()


def build_scenario(seed: int = DEFAULT_SEED) -> Dict[str, Any]:
    """The deterministic scenario: documents, queries, fact pairs, pinned instant.

    Same seed, same scenario, byte for byte. The documents carry ``id``,
    ``title``, ``content``, ``session``, ``created_at``, a ``_temporal`` view
    (what ``memory.MemoryFactors`` reads for the recency decay) and an optional
    ``scope`` (what ``smart_search``'s scope filter reads).
    """
    rng = random.Random(seed)
    projects = list(rng.sample(PROJECT_POOL, 4))
    lang_pairs = list(rng.sample(LANG_PAIRS, 4))
    contradiction_subject = rng.choice(CONTRADICTION_SUBJECTS)
    contradiction_object = rng.choice(CONTRADICTION_OBJECTS)
    duplicate_subject = rng.choice(DUPLICATE_SUBJECTS)
    duplicate_object = rng.choice(DUPLICATE_OBJECTS)
    complement_subjects = list(rng.sample(COMPLEMENT_SUBJECTS, 2))
    unknown_pair = list(rng.choice(UNKNOWN_OBJECTS))

    # One project per non-chain family, so the scope check has documents to keep
    # and documents to drop; drawn once per family and shared by its pair.
    family_projects = {
        "contradiction": rng.choice(projects),
        "duplicate": rng.choice(projects),
        "complementary": rng.choice(projects),
        "unknown": rng.choice(projects),
    }

    documents: List[Dict[str, Any]] = []
    pairs: List[Dict[str, Any]] = []
    chain: Dict[str, Dict[str, int]] = {p: {} for p in projects}
    next_id = 1

    def add(session: int, content: str, *, scope: Dict[str, Any], title: str) -> int:
        nonlocal next_id
        doc_id = next_id
        next_id += 1
        created_at = f"{SESSION_DATES[session - 1]}T09:00:00+00:00"
        documents.append(
            {
                "id": doc_id,
                "title": title,
                "content": content,
                "session": session,
                "created_at": created_at,
                # The projected temporal view MemoryFactors reads: updated_at
                # first, then created_at. Here the fact is never edited, so the
                # two coincide.
                "_temporal": {"created_at": created_at, "updated_at": created_at},
                "scope": dict(scope),
            }
        )
        return doc_id

    # Session 1: the obsolete ends of the four language chains.
    old_ids = []
    for project, (old_language, _) in zip(projects, lang_pairs):
        old_id = add(
            1,
            f"The project {project} runs on {old_language}.",
            scope={"project": project},
            title=f"session 1: {project} language (original)",
        )
        chain[project]["obsolete_id"] = old_id
        old_ids.append(old_id)
    add(1, FILLER_NOTES[0], scope={}, title="session 1: note")

    # Session 2: the asserted side of the contradiction pair and the first
    # statement of the duplicate pair.
    contradiction_assert_id = add(
        2,
        f"The {contradiction_subject} writes the {contradiction_object}.",
        scope={"project": family_projects["contradiction"]},
        title="session 2: contradiction (asserted)",
    )
    duplicate_first_id = add(
        2,
        f"The {duplicate_subject} deploys the {duplicate_object}.",
        scope={"project": family_projects["duplicate"]},
        title="session 2: duplicate (first)",
    )
    add(2, FILLER_NOTES[1], scope={}, title="session 2: note")

    # Session 3: the migrated ends of the four chains, and the complementary pair.
    for project, (_, new_language) in zip(projects, lang_pairs):
        new_id = add(
            3,
            f"The project {project} migrated to {new_language}.",
            scope={"project": project},
            title=f"session 3: {project} language (migrated)",
        )
        chain[project]["current_id"] = new_id
    complement_first_id = add(
        3,
        f"The {complement_subjects[0]} writes the daily report.",
        scope={"project": family_projects["complementary"]},
        title="session 3: complementary (first)",
    )
    complement_second_id = add(
        3,
        f"The {complement_subjects[1]} works on the weekly digest.",
        scope={"project": family_projects["complementary"]},
        title="session 3: complementary (second)",
    )
    add(3, FILLER_NOTES[2], scope={}, title="session 3: note")

    # Session 4: the denied side of the contradiction pair.
    contradiction_deny_id = add(
        4,
        f"The {contradiction_subject} never writes the {contradiction_object}.",
        scope={"project": family_projects["contradiction"]},
        title="session 4: contradiction (denied)",
    )
    add(4, FILLER_NOTES[3], scope={}, title="session 4: note")

    # Session 5: the duplicate pair repeats verbatim, months later.
    duplicate_second_id = add(
        5,
        f"The {duplicate_subject} deploys the {duplicate_object}.",
        scope={"project": family_projects["duplicate"]},
        title="session 5: duplicate (second)",
    )
    add(5, FILLER_NOTES[4], scope={}, title="session 5: note")

    # Session 6: the unknown pair, same subject, different objects, same day --
    # the one pair with no signal the rules can read.
    unknown_first_id = add(
        6,
        f"The cache runs the {unknown_pair[0]}.",
        scope={"project": family_projects["unknown"]},
        title="session 6: unknown (first)",
    )
    unknown_second_id = add(
        6,
        f"The cache runs the {unknown_pair[1]}.",
        scope={"project": family_projects["unknown"]},
        title="session 6: unknown (second)",
    )
    add(6, FILLER_NOTES[5], scope=dict(EXPIRED_NOTE_SCOPE), title="session 6: expired note")

    # The fact pairs the contradiction rules must resolve, with the verdict the
    # scenario's own construction expects. One entry per family, ordered by
    # session: the earlier memory is the one whose window closes.
    for project in projects:
        pairs.append(
            {
                "family": "temporal_change",
                "earlier_id": chain[project]["obsolete_id"],
                "later_id": chain[project]["current_id"],
                "expected_verdict": "temporal_change",
            }
        )
    pairs.extend(
        [
            {
                "family": "contradiction",
                "earlier_id": contradiction_assert_id,
                "later_id": contradiction_deny_id,
                "expected_verdict": "contradiction",
            },
            {
                "family": "duplicate",
                "earlier_id": duplicate_first_id,
                "later_id": duplicate_second_id,
                "expected_verdict": "duplicate",
            },
            {
                "family": "complementary",
                "earlier_id": complement_first_id,
                "later_id": complement_second_id,
                "expected_verdict": "complementary",
            },
            {
                "family": "unknown",
                "earlier_id": unknown_first_id,
                "later_id": unknown_second_id,
                "expected_verdict": "unknown",
            },
        ]
    )

    queries = [
        {
            "project": project,
            "text": f"Which language does the project {project} use now?",
            "relevant_ids": [chain[project]["current_id"]],
            "obsolete_ids": [chain[project]["obsolete_id"]],
        }
        for project in projects
    ]

    timeline = [
        {
            "session": index + 1,
            "date": SESSION_DATES[index],
            "documents": sum(1 for doc in documents if doc["session"] == index + 1),
        }
        for index in range(len(SESSION_DATES))
    ]

    return {
        "seed": seed,
        "documents": documents,
        "queries": queries,
        "pairs": pairs,
        "sessions": len(SESSION_DATES),
        "now": _now_epoch(),
        "timeline": timeline,
    }


# --- metric primitives ----------------------------------------------------------


def recovered_at_k(relevant: Sequence[Any], retrieved: Sequence[Any], k: int) -> bool:
    """Whether any judged id was returned within the top-k window."""
    if not relevant:
        return False
    return bool(set(relevant) & set(retrieved[:k]))


def missed_count(relevant: Sequence[Any], retrieved: Sequence[Any], k: int) -> int:
    """How many judged relevant items the top-k window did not return."""
    return len(set(relevant) - set(retrieved[:k]))


def _percentile(values: Sequence[float], fraction: float) -> float:
    """The same percentile formulas the main harness and ``scaling_bench`` use."""
    ordered = sorted(values)
    if fraction >= 1.0:
        return ordered[-1]
    return ordered[int(len(ordered) * fraction)]


# --- the four component evaluations ----------------------------------------------


def _docs_by_id(scenario: Dict[str, Any]) -> Dict[Any, Dict[str, Any]]:
    return {doc["id"]: doc for doc in scenario["documents"]}


def evaluate_conflicts(scenario: Dict[str, Any]) -> Dict[str, Any]:
    """The contradiction/invalidation components over the scenario's fact pairs.

    ``contradiction.decide`` must reproduce every expected verdict; the binding
    verdicts must record an invalidation against the earlier memory that is in
    force at the pinned instant; the non-binding verdicts must record nothing.
    ``resolve_invalidations`` then gives the factor view: 0.0 for an invalidated
    memory, 1.0 for everything else.
    """
    now = scenario["now"]
    docs = _docs_by_id(scenario)
    decisions = [
        decide(docs[pair["earlier_id"]], docs[pair["later_id"]], now=now)
        for pair in scenario["pairs"]
    ]
    entries = invalidations_from_decisions(decisions, now=now)
    in_force = resolve_invalidations(scenario["documents"], entries, now=now)

    conflicts: List[Dict[str, Any]] = []
    for pair, decision in zip(scenario["pairs"], decisions):
        binding_expected = pair["expected_verdict"] in INVALIDATING_VERDICTS
        entry = next((e for e in entries if e["id"] == decision.src_id), None)
        recorded = (
            decision.verdict in INVALIDATING_VERDICTS
            and entry is not None
            and entry.get("superseded_by") == decision.dst_id
        )
        forced = decision.src_id in in_force
        state_correct = (recorded and forced) if binding_expected else (entry is None and not forced)
        conflicts.append(
            {
                "family": pair["family"],
                "earlier_id": decision.src_id,
                "later_id": decision.dst_id,
                "expected_verdict": pair["expected_verdict"],
                "observed_verdict": decision.verdict,
                "verdict_correct": decision.verdict == pair["expected_verdict"],
                "relation": decision.relation,
                "invalidation_recorded": recorded,
                "invalidation_target": entry.get("id") if entry else None,
                "superseded_by": entry.get("superseded_by") if entry else None,
                "invalidation_in_force": forced,
                "state_correct": state_correct,
            }
        )

    resolved = sum(
        1 for c in conflicts if c["verdict_correct"] and c["state_correct"]
    ) / len(conflicts)
    factors = {
        doc["id"]: (0.0 if doc["id"] in in_force else 1.0)
        for doc in scenario["documents"]
    }
    return {
        "conflicts": conflicts,
        "conflict_resolved": resolved,
        "factors": factors,
        "decisions": decisions,
        "entries": entries,
        "in_force": in_force,
    }


def evaluate_temporal(scenario: Dict[str, Any]) -> Dict[str, Any]:
    """``memory.MemoryFactors`` at the pinned instant: current above obsolete.

    The recency decay is what separates the migrated fact from the one it
    superseded when keyword overlap alone cannot. Both boosts are read with one
    injected clock, so the ordering is a fact of the scenario, not of the wall.
    """
    now = scenario["now"]
    factors = MemoryFactors(clock=lambda: now)
    docs = _docs_by_id(scenario)
    chains = []
    for query in scenario["queries"]:
        obsolete = docs[query["obsolete_ids"][0]]
        current = docs[query["relevant_ids"][0]]
        obsolete_boost = factors.boost(obsolete, now=now)
        current_boost = factors.boost(current, now=now)
        chains.append(
            {
                "project": query["project"],
                "obsolete_id": obsolete["id"],
                "current_id": current["id"],
                "obsolete_boost": obsolete_boost,
                "current_boost": current_boost,
                "ordering_correct": current_boost > obsolete_boost,
            }
        )
    return {"chains": chains}


def evaluate_graph(scenario: Dict[str, Any], decisions: Sequence[Any]) -> Dict[str, Any]:
    """``memory_graph``: the binding verdicts as edges, expanded back to targets.

    Only the two relation names the graph vocabulary carries and the binding
    verdicts justify are recorded (``supersedes``, ``contradicts``); each
    ``supersedes`` edge is then expanded from its source, and the successor must
    come back -- the graph's one-hop answer to "what replaced this fact?".
    """
    graph = MemoryGraph()
    try:
        edges: List[Dict[str, Any]] = []
        supersede_edges = 0
        recovered = 0
        for decision in decisions:
            kind = RELATION_FOR_VERDICT.get(decision.verdict)
            if kind not in ("supersedes", "contradicts") or kind not in RELATION_KINDS:
                continue
            graph.add(
                decision.src_id,
                decision.dst_id,
                kind,
                weight=decision.weight,
                valid_from=_iso_of(decision.valid_at),
                invalid_at=_iso_of(decision.invalid_at),
            )
            edges.append(
                {
                    "src_id": decision.src_id,
                    "dst_id": decision.dst_id,
                    "kind": kind,
                    "weight": decision.weight,
                }
            )
            if kind == "supersedes":
                supersede_edges += 1
                expansion = graph.expand([decision.src_id])
                if any(row.dst_id == decision.dst_id for row in expansion.added):
                    recovered += 1
        return {
            "graph": graph.name(),
            "edges_recorded": len(edges),
            "edges": edges,
            "supersede_edges": supersede_edges,
            "supersede_expansion_recovered": recovered,
        }
    finally:
        graph.close()


def _pool(scenario: Dict[str, Any], query: str) -> List[Dict[str, Any]]:
    """The candidate pool for one query, carrying the scope of every document.

    The scorer is ``run_benchmark``'s own ``keyword_score`` -- the same class of
    scorer the shipped keyword fallback uses, reused instead of re-implemented.

    Each row also carries the same ``_temporal`` projection real ``EngramSource``
    candidates carry (``sources.TemporalFields``, ``updated_at`` before
    ``created_at``), so the evaluated path ranks rows exactly the way the
    production keyword path does -- the recency tie-break reads this view.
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
    scenario: Dict[str, Any], top_k: int, retriever: SmartRetrieval
) -> List[Dict[str, Any]]:
    """The per-query retrieval rows: the whole per-query retrieval, timed.

    The timed region is the pool build plus ``smart_search``, the same region
    ``scaling_bench`` times; ``tokens_consumed`` is the documented stdlib
    estimate over the retrieved documents' title and content.
    """
    docs = _docs_by_id(scenario)
    rows: List[Dict[str, Any]] = []
    for query in scenario["queries"]:
        started = time.perf_counter()
        pool = _pool(scenario, query["text"])
        ranked = retriever.smart_search(query["text"], keyword_results=pool, top_k=top_k)
        latency_ms = (time.perf_counter() - started) * 1000.0
        ids = [row["id"] for row in ranked if row.get("id") is not None]
        tokens = sum(
            estimate_tokens(
                f"{docs[i].get('title', '')} {docs[i].get('content', '')}"
            )
            for i in ids
            if i in docs
        )
        rows.append(
            {
                "query": query["text"],
                "project": query["project"],
                "relevant": list(query["relevant_ids"]),
                "obsolete": list(query["obsolete_ids"]),
                "retrieved": ids,
                "tokens_consumed": tokens,
                "latency_ms": latency_ms,
            }
        )
    return rows


def evaluate_scope(scenario: Dict[str, Any], top_k: int, retriever: SmartRetrieval) -> Dict[str, Any]:
    """The scope filter of ``smart_search``: a project scope keeps only that project.

    One chain query with ``scope={"project": ...}``: every returned document must
    carry the scoped project, and documents of other projects (or without any)
    must never reach the ranking. The assertion is a subset statement, so it does
    not depend on when the run happens.
    """
    query = scenario["queries"][0]
    pool = _pool(scenario, query["text"])
    ranked = retriever.smart_search(
        query["text"], keyword_results=pool, top_k=top_k, scope={"project": query["project"]}
    )
    docs = _docs_by_id(scenario)
    returned = [row["id"] for row in ranked if row.get("id") is not None]
    projects = {
        docs[i].get("scope", {}).get("project") for i in returned if i in docs
    }
    return {
        "query": query["text"],
        "scope": {"project": query["project"]},
        "returned_ids": returned,
        "returned_projects": sorted(str(p) for p in projects),
        "passed": projects == {query["project"]},
    }


# --- aggregation and the report ----------------------------------------------------


def aggregate(rows: Sequence[Dict[str, Any]], top_k: int) -> Dict[str, Any]:
    """The measured metrics over the retrieval rows, by plain arithmetic."""
    count = len(rows)
    hit_keys = ("current_fact_hit@1", "current_fact_hit@5", f"current_fact_hit@{top_k}")
    obsolete_keys = ("obsolete_recovered@1", "obsolete_recovered@5", f"obsolete_recovered@{top_k}")
    ks = (1, 5, top_k)
    metrics: Dict[str, Any] = {}
    for key, k in zip(hit_keys, ks):
        metrics[key] = sum(
            1.0 for row in rows if recovered_at_k(row["relevant"], row["retrieved"], k)
        ) / count
    for key, k in zip(obsolete_keys, ks):
        metrics[key] = sum(
            1.0 for row in rows if recovered_at_k(row["obsolete"], row["retrieved"], k)
        ) / count
    missed_total = sum(missed_count(row["relevant"], row["retrieved"], top_k) for row in rows)
    tokens_total = sum(row["tokens_consumed"] for row in rows)
    latencies = [row["latency_ms"] for row in rows]
    metrics.update(
        {
            "missed": missed_total,
            "missed_mean": missed_total / count,
            "tokens_consumed": tokens_total,
            "tokens_consumed_mean": tokens_total / count,
            "p50_latency_ms": _percentile(latencies, 0.50),
            "p95_latency_ms": _percentile(latencies, 0.95),
        }
    )
    return metrics


def run_memory_eval(seed: int = DEFAULT_SEED, top_k: int = DEFAULT_TOP_K) -> Dict[str, Any]:
    """The full measurement: scenario, four component evaluations, the report."""
    scenario = build_scenario(seed)
    conflicts = evaluate_conflicts(scenario)
    temporal = evaluate_temporal(scenario)
    graph_result = evaluate_graph(scenario, conflicts["decisions"])
    retriever = SmartRetrieval(provider=KeywordProvider(), strict=False)
    rows = evaluate_retrieval(scenario, top_k, retriever)
    scope = evaluate_scope(scenario, top_k, retriever)
    metrics = aggregate(rows, top_k)
    metrics["conflict_resolved"] = conflicts["conflict_resolved"]
    families: Dict[str, int] = {}
    for pair in scenario["pairs"]:
        families[pair["family"]] = families.get(pair["family"], 0) + 1
    return {
        "scenario": {
            "name": "longmem-inspired-conversational-memory",
            "label": _SCENARIO_LABEL,
            "disclaimer": _SCENARIO_DISCLAIMER,
            "sessions": scenario["sessions"],
            "documents": len(scenario["documents"]),
            "queries": len(scenario["queries"]),
            "fact_pairs": len(scenario["pairs"]),
            "families": families,
            "timeline": scenario["timeline"],
            "pinned_now": NOW_ISO,
        },
        "seed": seed,
        "top_k": top_k,
        "corpus": {
            "documents": len(scenario["documents"]),
            "sessions": scenario["sessions"],
            "queries": len(scenario["queries"]),
        },
        "metrics": metrics,
        "per_query": rows,
        "conflicts": conflicts["conflicts"],
        "invalidation_factors": conflicts["factors"],
        "temporal": temporal["chains"],
        "graph": graph_result,
        "scope_check": scope,
        "method": _METHOD,
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }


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
        "--top-k",
        type=int,
        default=DEFAULT_TOP_K,
        metavar="N",
        help=f"results per query (default: {DEFAULT_TOP_K})",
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
    report = run_memory_eval(seed=args.seed, top_k=args.top_k)
    text = json.dumps(report, indent=2, ensure_ascii=False)
    print(text)
    if args.out:
        Path(args.out).write_text(text + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())