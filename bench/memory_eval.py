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
  pinned instant, checking the current fact outranks its obsolete predecessor;
* abstention slice (T27): deterministic queries whose subject appears in no
  document of the corpus, measured through the same keyword path -- what the
  shipped retrieval does when nothing supports the query;
* per-ability breakdown: the scenario families and the new slice mapped onto
  the LongMemEval ability vocabulary (information_extraction,
  multi_session_reasoning, temporal_reasoning, knowledge_update, abstention),
  reported under ``ability_slices`` beside the pinned metrics, which keep
  their exact keys and values;
* metamemory calibration slice (T32): the ranking's own confidence --
  ``src/metamemory.confidence_from_results`` over the ranked rows of each
  chain query (enriched read-only with the temporal projection the ranking's
  recency tie-break read), scored against the gold top-1 verdict -- reported
  under the top-level ``calibration`` key with the expected calibration error,
  the reliability bins and the abstention-confidence check. It adds no key to
  ``metrics``: the pinned metrics keep their exact keys and values;
* prospective memory slice (T33): ``src/memory_prospective``'s pure functions
  over seeded intentions -- time-due (including the exact boundary and an
  equal-due pair), time-future, event-matching, event-nonmatching, completed
  and cancelled -- measured at the pinned instant; reported under the
  top-level ``prospective`` key with exact, pinned scenario metrics. It adds
  no key to ``metrics``: the pinned metrics keep their exact keys and values;
* procedural memory slice (T34): ``src/memory_procedural``'s pure functions
  over seeded procedures -- ordered steps, prior success/failure records,
  query selection, success-rate arithmetic, outcome recording and
  determinism -- reported under the top-level ``procedural`` key with exact,
  pinned scenario metrics. It adds no key to ``metrics``: the pinned metrics
  keep their exact keys and values.
* retention memory slice (T35): ``src/memory_retention``'s pure functions
  over seeded items -- the adaptive forgetting/retention policy (append-only
  archival and validity, never physical deletion) measured on fresh
  high-salience, old-unused, recently-accessed, invalidated and
  already-archived items -- reported under the top-level ``retention`` key
  with exact, pinned scenario metrics. It adds no key to ``metrics``: the
  pinned metrics keep their exact keys and values.
* activation memory slice (T36): ``src/memory_activation``'s pure functions
  over a seeded small relation graph on the scenario's own document ids --
  spreading activation with per-hop and time decay, measured on a chain +
  branch + invalidated-edge graph: nearest-neighbour amplification top-1
  accuracy against gold, the invalidated edge never activated, the §5.5
  budget respected and determinism -- reported under the top-level
  ``activation`` key with exact, pinned scenario metrics. It adds no key to
  ``metrics``: the pinned metrics keep their exact keys and values.
* schema memory slice (T37): ``src/memory_schema``'s pure functions over
  seeded episodes -- deterministic episode-to-schema gist extraction measured
  for compression vs coverage on two tag groups (one at the support boundary,
  one below) plus an untagged episode -- reported under the top-level
  ``schema`` key with exact, pinned scenario metrics. It adds no key to
  ``metrics``: the pinned metrics keep their exact keys and values.
* transactive memory slice (T38): ``src/memory_transactive``'s pure functions
  over seeded multi-agent records across the existing scopes -- the
  who-knows-what index measured on a three-owner scenario with overlapping and
  distinct topics: who-knows top-1 accuracy against gold, the scope filter
  respected and determinism -- reported under the top-level ``transactive``
  key with exact, pinned scenario metrics. It adds no key to ``metrics``: the
  pinned metrics keep their exact keys and values.
* executive memory slice (T39): the executive working-memory operations of
  the L0 ``WorkingMemoryAdapter`` (update in place, inhibit/release as
  reversible suppression) measured on a seeded sequence -- writes beyond
  capacity, an LRU refresh, an overflow eviction, an in-place update whose
  preserved position the next eviction proves, and a loud refusal on an
  evicted id -- plus the source-monitoring query ``MemoryManager.sources_for``
  measured on a manager lifecycle (save -> consolidate -> update -> history),
  reported under the top-level ``executive`` key with exact, pinned scenario
  metrics. It adds no key to ``metrics``: the pinned metrics keep their exact
  keys and values.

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
temporal table, the graph expansion result, the scope check, the
``ability_slices`` breakdown (the five ability slices; the pinned metrics keep
their shape and values, and the slice numbers are derived from the same
structures the pinned metrics are measured over), the ``calibration`` slice
(the metamemory confidence of the ranking, measured with ECE on this scenario)
and the ``prospective`` slice (the seeded intentions measured at the pinned
instant, T33) and the ``procedural`` slice (the seeded procedures measured
through the module's pure functions, T34) and the ``retention`` slice (the
seeded retention items measured through the module's pure functions, T35) and
the ``activation`` slice (the seeded relation graph spread through the
activation module's pure functions, T36) and the ``schema`` slice (the seeded
episodes generalized through the schema module's pure functions, T37) and the
``transactive`` slice (the seeded multi-agent records indexed as who-knows-what,
T38) and the ``executive`` slice (the seeded working-memory sequence measured
through the L0 adapter's executive operations and the manager's
source-monitoring query, T39).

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
from typing import Any, Dict, List, Optional, Sequence, Tuple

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
from memory_graph import (  # noqa: E402
    EXPANSION_TOTAL_FACTOR,
    RELATION_KINDS,
    MemoryGraph,
    Relation,
)
from memory_activation import (  # noqa: E402
    spread_activation,
    top_activated,
)
from memory_prospective import (  # noqa: E402
    Intention,
    complete_intention,
    due_intentions,
    pending_intentions,
    trigger_event,
    upcoming_intentions,
)
from memory_procedural import (  # noqa: E402
    Procedure,
    Step,
    rank_procedures,
    record_outcome,
    success_rate,
)
from memory_retention import (  # noqa: E402
    DEFAULT_HALF_LIFE_DAYS,
    RetentionItem,
    archive_items,
    classify_retention,
    retention_score,
)
from memory_schema import (  # noqa: E402
    DEFAULT_MAX_GIST_TOKENS,
    DEFAULT_MIN_SUPPORT,
    compression_ratio,
    derive_schemas,
    gist_coverage_all,
)
from memory_transactive import (  # noqa: E402
    KnowsRecord,
    build_index,
    who_knows,
)
from memory_stack import (  # noqa: E402
    EpisodicMemoryAdapter,
    Observation,
    ShortTermMemoryAdapter,
    WorkingMemoryAdapter,
)
from memory_manager import MemoryManager, SourceRecord  # noqa: E402
from memory_reflection import (  # noqa: E402
    CandidateRecord,
    Record,
    ReflectionEntry,
    ReflectionReport,
)
from metamemory import (  # noqa: E402
    confidence_from_results,
    expected_calibration_error,
    reliability_bins,
)
from providers import KeywordProvider  # noqa: E402
from run_benchmark import estimate_tokens, keyword_score, tokenize  # noqa: E402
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


# --- the abstention slice (T27) ---------------------------------------------------
#
# LongMemEval's abstention ability asks what a memory system does when the
# question has no answer in the conversations it holds. The scenario's corpus
# supports every chain query, so the slice builds its own queries: held-out
# vocabulary the corpus cannot support, so ``keyword_score`` (the overlap
# coefficient) is exactly 0.0 against every document. The shipped retrieval is
# then measured honestly on them -- no criterion is invented that the code does
# not already carry.

# Held-out words, disjoint from every vocabulary the scenario uses (project
# names, language names, subjects/objects, filler notes, titles). The build
# filters them against the actual corpus token set of the seed anyway, so a
# collision can never silently leak.
ABSTENTION_WORD_POOL = (
    "quartz", "meadow", "lantern", "orchid", "compass", "velvet", "thistle",
    "marble", "copper", "willow", "cinnamon", "pavilion", "tundra", "glacier",
    "pebble", "ivory", "walnut", "saffron", "meridian", "citadel", "fjord",
    "basalt", "obsidian", "topaz", "garnet", "heather", "juniper",
)

# Templates whose fixed words are also disjoint from the corpus vocabulary
# (stopwords are stripped by ``tokenize`` and contribute nothing). The build
# asserts the disjointness of the finished query instead of trusting the table.
ABSTENTION_TEMPLATES = (
    "What did the {a} promise about the {b} during the winter stay?",
    "Where did the {a} mention the {b} before the autumn trip?",
    "Who agreed to the {a} plan after the {b} visit?",
    "Why did the {a} replace the {b} before the summer break?",
    "How was the {a} described during the {b} interview?",
    "Which {a} was mentioned alongside the {b} at the spring meeting?",
)

# The criterion, grounded in the shipped code rather than invented: the
# retrieval presents no confident match when the ranking is empty or every
# returned row carries ``keyword_score == 0.0``. That is exactly the
# "lexical signal is not conclusive" threshold ``gating.should_use_semantics``
# already uses (``top_score <= 0.0`` opens the gate instead of trusting the
# keyword order). On the evaluated keyword path ``hybrid_score`` equals
# ``keyword_score`` (the invalidation stage is off, factor 1.0), so the top of
# either key says the same thing.
ABSTENTION_CRITERION = (
    "abstention_correct: the retrieval presents no confident match -- the "
    "ranking is empty, or every returned row carries keyword_score == 0.0. "
    "This is the same 'lexical signal is not conclusive' threshold "
    "gating.should_use_semantics uses (top_score <= 0.0). On the evaluated "
    "keyword path hybrid_score == keyword_score (invalidation stage off), so "
    "the top keyword_score and the top hybrid_score say the same thing."
)

# The measured finding beside the number (T30): the keyword branch now
# abstains on zero-overlap queries. Before T30 it returned up to ``top_k``
# rows, all scored 0.0, for a query the corpus cannot support -- the only
# empty-return path was an empty or fully scope-filtered pool, and the gate in
# ``gating.should_use_semantics`` was not consulted on the KeywordProvider path.
# The branch now applies that same "lexical signal is not conclusive" threshold
# (best keyword score ``<= 0.0``) and returns ``[]`` after scope filtering.
ABSTENTION_FINDING = (
    "Measured improvement (T30): the keyword branch now abstains on queries "
    "with no lexical overlap -- when the best candidate keyword_score is "
    "<= 0.0 it returns [] after scope filtering, consistent with the "
    "'lexical signal is not conclusive' threshold gating.should_use_semantics "
    "already uses. Measured on this slice (seed 42): "
    "strict_empty_ranking_rate 0.0 -> 1.0 and abstention_rate 1.0; every "
    "other pinned metric (current_fact_hit, obsolete_recovered, "
    "conflict_resolved, tokens) is unchanged. Before T30 the branch returned "
    "up to top_k rows, all with score 0.0, for zero-overlap queries."
)


def build_abstention_queries(seed: int = DEFAULT_SEED) -> List[Dict[str, Any]]:
    """Deterministic queries the corpus cannot support.

    Each query is built from held-out words drawn with one ``random.Random(seed)``
    stream (a separate stream from ``build_scenario``'s, so the scenario is
    untouched), filtered against the seed's actual corpus token set. The build
    then asserts the finished query's tokens (same tokenization as
    ``keyword_score``) share nothing with the corpus: zero overlap is verified,
    not assumed. Same seed, same queries.
    """
    scenario = build_scenario(seed)
    corpus_tokens = set()
    for doc in scenario["documents"]:
        corpus_tokens.update(tokenize(f"{doc.get('title', '')} {doc.get('content', '')}"))

    available = [word for word in ABSTENTION_WORD_POOL if word not in corpus_tokens]
    if len(available) < 2 * len(ABSTENTION_TEMPLATES):
        raise ValueError(
            "the held-out pool shrank below the slice's needs "
            f"({len(available)} < {2 * len(ABSTENTION_TEMPLATES)})"
        )

    rng = random.Random(seed)
    queries: List[Dict[str, Any]] = []
    for template in ABSTENTION_TEMPLATES:
        first, second = rng.sample(available, 2)
        text = template.format(a=first, b=second)
        overlap = set(tokenize(text)) & corpus_tokens
        if overlap:
            raise ValueError(
                f"abstention query leaks corpus tokens {sorted(overlap)}: {text!r}"
            )
        queries.append({"text": text, "zero_overlap_verified": True})
    return queries


def evaluate_abstention(
    scenario: Dict[str, Any],
    top_k: int,
    retriever: SmartRetrieval,
    queries: Optional[Sequence[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """The shipped retrieval measured on the no-support queries.

    Same pool build and same ``smart_search`` call as ``evaluate_retrieval`` --
    nothing re-implemented -- then the documented criterion (``criterion`` below)
    is applied to what actually came back, and the strict empty-ranking rate is
    recorded beside it so the finding stays visible. ``queries`` defaults to the
    seed's own abstention queries, built from the scenario's seed.
    """
    if queries is None:
        queries = build_abstention_queries(scenario["seed"])
    rows: List[Dict[str, Any]] = []
    for query in queries:
        pool = _pool(scenario, query["text"])
        ranked = retriever.smart_search(query["text"], keyword_results=pool, top_k=top_k)
        ids = [row["id"] for row in ranked if row.get("id") is not None]
        top_keyword = max((float(row.get("keyword_score", 0.0)) for row in ranked), default=0.0)
        top_hybrid = max((float(row.get("hybrid_score", 0.0)) for row in ranked), default=0.0)
        empty = not ranked
        rows.append(
            {
                "query": query["text"],
                "zero_overlap_verified": bool(query.get("zero_overlap_verified")),
                "returned_ids": ids,
                "returned_count": len(ids),
                "top_keyword_score": top_keyword,
                "top_hybrid_score": top_hybrid,
                "empty_ranking": empty,
                "abstention_correct": empty or top_keyword == 0.0,
            }
        )
    count = len(rows)
    correct = sum(1 for row in rows if row["abstention_correct"])
    strict_empty = sum(1 for row in rows if row["empty_ranking"])
    return {
        "queries": count,
        "abstention_correct_count": correct,
        "abstention_rate": correct / count,
        "strict_empty_ranking_rate": strict_empty / count,
        "criterion": ABSTENTION_CRITERION,
        "finding": ABSTENTION_FINDING,
        "rows": rows,
    }


# --- the per-ability breakdown (T27) ---------------------------------------------

# The LongMemEval ability vocabulary, used only as a reporting shape. The
# scenario is our own deterministic construction (S17) and no comparative
# percentage claim is made against LongMemEval, LoCoMo or any other benchmark
# (S18); the disclaimer lives in the note below and in the scenario label.
ABILITY_VOCABULARY = (
    "information_extraction",
    "multi_session_reasoning",
    "temporal_reasoning",
    "knowledge_update",
    "abstention",
)

ABILITY_SLICE_NOTE = (
    "The ability names follow the LongMemEval reporting shape only. The "
    "scenario is our own deterministic offline construction, not LongMemEval "
    "(S17), and no comparative percentage claim is made against LongMemEval, "
    "LoCoMo or any other benchmark (S18). Every number here is derived from "
    "the same structures the pinned metrics are measured over; nothing in "
    "``metrics`` changes."
)


def compute_ability_slices(
    conflicts: Dict[str, Any],
    temporal: Dict[str, Any],
    rows: Sequence[Dict[str, Any]],
    abstention: Dict[str, Any],
    top_k: int,
) -> Dict[str, Any]:
    """One measured slice per LongMemEval ability name.

    Every number is plain arithmetic over the report's own structures (the
    retrieval rows, the conflict entries, the temporal chains, the abstention
    rows), so the breakdown cannot drift from the pinned evidence it
    summarises. The mapping covers every scenario family exactly once: four
    mapped, the no-signal ``unknown`` family explicitly unmapped.
    """
    count = len(rows)

    def hit_at(k: int) -> float:
        return sum(
            1.0 for row in rows if recovered_at_k(row["relevant"], row["retrieved"], k)
        ) / count

    information_extraction = {
        "description": (
            "retrieve the fact stated in an earlier session: the current end "
            "of each language chain, asked for by the four chain queries"
        ),
        "queries": count,
        "current_fact_hit@1": hit_at(1),
        "current_fact_hit@5": hit_at(5),
        f"current_fact_hit@{top_k}": hit_at(top_k),
    }

    msr_pairs = [
        entry for entry in conflicts["conflicts"]
        if entry["family"] in ("duplicate", "complementary")
    ]
    multi_session_reasoning = {
        "description": (
            "reason over facts that span sessions: a verbatim repeat months "
            "apart and two complementary statements about different subjects"
        ),
        "families": ["duplicate", "complementary"],
        "pairs": len(msr_pairs),
        "resolved": sum(1 for entry in msr_pairs if entry["state_correct"]),
        "rate": sum(1 for entry in msr_pairs if entry["state_correct"]) / len(msr_pairs),
    }

    tr_pairs = [
        entry for entry in conflicts["conflicts"] if entry["family"] == "temporal_change"
    ]
    chains = temporal["chains"]
    temporal_reasoning = {
        "description": (
            "order facts across time: the migrated fact is judged temporal_change "
            "and its recency boost outranks the one it superseded"
        ),
        "families": ["temporal_change"],
        "pairs": len(tr_pairs),
        "verdict_correct": sum(1 for entry in tr_pairs if entry["verdict_correct"]),
        "verdict_rate": sum(1 for entry in tr_pairs if entry["verdict_correct"]) / len(tr_pairs),
        "chains": len(chains),
        "ordering_correct": sum(1 for chain in chains if chain["ordering_correct"]),
        "ordering_rate": (
            sum(1 for chain in chains if chain["ordering_correct"]) / len(chains)
        ),
    }

    ku_pairs = [
        entry for entry in conflicts["conflicts"]
        if entry["family"] in ("temporal_change", "contradiction")
    ]
    knowledge_update = {
        "description": (
            "use the updated fact: the superseded/contradicted memory is "
            "invalidated in force (scored 0.0, not deleted) and no longer leads "
            "the query that asks for the current one"
        ),
        "families": ["temporal_change", "contradiction"],
        "pairs": len(ku_pairs),
        "invalidation_state_correct": sum(
            1 for entry in ku_pairs if entry["verdict_correct"] and entry["state_correct"]
        ),
        "rate": sum(
            1 for entry in ku_pairs if entry["verdict_correct"] and entry["state_correct"]
        ) / len(ku_pairs),
        "obsolete_recovered@1": sum(
            1.0 for row in rows if recovered_at_k(row["obsolete"], row["retrieved"], 1)
        ) / count,
    }

    mapping = {
        "information_extraction": {
            "families": [],
            "scenario_sources": [
                "the four chain queries: the current fact stated in an earlier session"
            ],
        },
        "multi_session_reasoning": {"families": ["duplicate", "complementary"]},
        "temporal_reasoning": {"families": ["temporal_change"]},
        "knowledge_update": {"families": ["temporal_change", "contradiction"]},
        "abstention": {
            "families": [],
            "slice": "queries whose subject appears in no document of the corpus",
        },
        "unmapped_families": {
            "families": ["unknown"],
            "reason": (
                "the closed verdict vocabulary's no-signal verdict: it exercises "
                "the contradiction rules (a pair no rule can read must record "
                "nothing), which is not a LongMemEval ability; kept in the "
                "family counts for completeness"
            ),
        },
    }

    return {
        "note": ABILITY_SLICE_NOTE,
        "mapping": mapping,
        "information_extraction": information_extraction,
        "multi_session_reasoning": multi_session_reasoning,
        "temporal_reasoning": temporal_reasoning,
        "knowledge_update": knowledge_update,
        "abstention": abstention,
    }


# --- the metamemory calibration slice (T32) ---------------------------------------
#
# The ranking's confidence in itself, measured with the expected calibration
# error over the scenario's own gold verdicts. The confidence is read from the
# ranked rows the shipped retrieval already produced (``hybrid_score``, the
# documented ordering key, with ``keyword_score`` as fallback -- see
# ``src/metamemory``): no result-contract key is added or changed (S3), and the
# numbers are a function of this deterministic scenario (S4). It is a scenario
# metric, not a LongMemEval ability (S17/S18), and it rides beside ``metrics``,
# which keep their exact keys and values.

CALIBRATION_N_BINS = 10

CALIBRATION_LABEL = (
    "own deterministic scenario calibration slice (T32/S5): the ranking's "
    "confidence estimated by src/metamemory.confidence_from_results over the "
    "scenario's own queries, measured with the expected calibration error. A "
    "scenario metric of this deterministic construction, not LongMemEval "
    "(S17), and no comparative percentage claim against any benchmark (S18)."
)

CALIBRATION_METHOD = (
    "confidence: src/metamemory.confidence_from_results over the ranked rows "
    "of each chain query (hybrid_score, the documented ordering key, with "
    "keyword_score as fallback), enriched read-only with the _temporal "
    "projection each pool row carries: the returned rows strip that view by "
    "design (the result contract never grows a key), but the ranking's recency "
    "tie-break decided the tied top on exactly that projection, so the slice "
    "hands the evidence reader what actually decided the order. Formula: the "
    "top strength scales the stronger of the lexical margin or the recency "
    "edge (winner newer than the runner-up, saturating at a documented 30-day "
    "prior -- a stated prior, not a fitted parameter). Correctness: the gold "
    "top-1 verdict -- the retrieved first row is the query's current fact; "
    "ECE: src/metamemory.expected_calibration_error with 10 equal-width bins "
    "over the four chain-query pairs; abstention check: the same confidence "
    "over the seed's zero-overlap abstention queries, where the keyword branch "
    "abstains (T30) and the ranking is empty, so confidence reads the "
    "abstention floor 0.0. CAVEAT: this is our own deterministic scenario, "
    "not LongMemEval (S17), and no comparative percentage claim is made "
    "against any benchmark (S18); the measured numbers are scenario metrics. "
    "Measured before the recency evidence term (seed 42): the current and "
    "obsolete facts tie on keyword_score, the margin is 0, confidence read "
    "0.0 while every gold top-1 was correct -- confidence_ece 1.0. After: "
    "the tied winner is 70 days newer than its runner-up (past saturation), "
    "confidence reads the structural overlap 3/7 and confidence_ece is 4/7 -- "
    "systematic under-confidence, not error. Offline, stdlib only, "
    "deterministic per seed."
)


# --- the prospective memory slice (T33) ------------------------------------------
#
# The "remembering to remember" surface of S6, measured on this scenario's own
# deterministic construction: seeded intentions covering time-due (including
# the exact boundary and an equal-due pair that pins the total order),
# time-future, event-matching, event-nonmatching, completed and cancelled,
# measured through src/memory_prospective's pure functions at the pinned
# instant. Every metric is exact arithmetic over the seeded intentions -- no
# quality claim (S4), no result-contract key added (S3), and the slice is our
# own scenario, not LongMemEval (S17/S18).

# The queried event name: part of the slice's structure, seed-independent.
PROSPECTIVE_EVENT = "deploy-freeze"

PROSPECTIVE_LABEL = (
    "own deterministic scenario prospective slice (T33/S6): intentions with "
    "time and event triggers, measured through src/memory_prospective's pure "
    "functions at the pinned instant. Deterministic scenario metrics, not a "
    "quality claim; not LongMemEval (S17), and no comparative percentage "
    "claim against any benchmark (S18)."
)

PROSPECTIVE_DISCLAIMER = (
    "Deterministic scenario metrics, not a quality claim: every number here "
    "is exact arithmetic over this scenario's own seeded intentions at the "
    "pinned instant, measured through the shipped module's pure functions."
)

PROSPECTIVE_METHOD = (
    "src/memory_prospective pure functions over the seeded intentions: "
    "due_intentions (pending time-triggered, due_at <= now, boundary "
    "inclusive), trigger_event (pending event-triggered, exact event-name "
    "match), complete_intention (idempotent, the original completed_at "
    "preserved), pending_intentions and upcoming_intentions. The clock is "
    "injected: now is the scenario's pinned NOW_ISO. Offline, stdlib only, "
    "deterministic per seed."
)


def build_prospective_intentions(seed: int = DEFAULT_SEED) -> Tuple[Intention, ...]:
    """The slice's seeded intentions: the structure is fixed, the names are seeded.

    Eight intentions covering the whole status/trigger space -- two pending
    time-triggered due in the past (the equal-due pair whose created_at pins
    the total order), one pending due exactly at the pinned instant (the
    inclusive boundary), one pending due in the future, one pending
    event-triggered matching the queried event, one pending event-triggered
    not matching, one done with its original completion stamp, and one
    cancelled. Only the content names come from the seed's stream (a separate
    ``random.Random(seed)`` stream from ``build_scenario``'s, so the scenario
    is untouched); ids, kinds, statuses and instants are fixed, so every
    metric is seed-independent.
    """
    rng = random.Random(seed)
    projects = rng.sample(PROJECT_POOL, 3)
    return (
        Intention(
            id="prospective-due-past",
            content=f"Send the {projects[0]} status update.",
            trigger_kind="at",
            due_at="2026-07-01T00:00:00+00:00",
            created_at="2026-06-20T09:00:00+00:00",
        ),
        Intention(
            id="prospective-due-past-b",
            content=f"Draft the {projects[1]} migration note.",
            trigger_kind="at",
            due_at="2026-07-01T00:00:00+00:00",
            created_at="2026-06-22T09:00:00+00:00",
        ),
        Intention(
            id="prospective-due-exact",
            content=f"Review the {projects[2]} budget.",
            trigger_kind="at",
            due_at=NOW_ISO,
            created_at="2026-06-25T09:00:00+00:00",
        ),
        Intention(
            id="prospective-due-future",
            content=f"Schedule the {projects[0]} retrospective.",
            trigger_kind="at",
            due_at="2026-08-01T00:00:00+00:00",
            created_at="2026-06-28T09:00:00+00:00",
        ),
        Intention(
            id="prospective-event-match",
            content=f"Freeze the {projects[1]} release train.",
            trigger_kind="event",
            event=PROSPECTIVE_EVENT,
            created_at="2026-06-18T09:00:00+00:00",
        ),
        Intention(
            id="prospective-event-other",
            content=f"Cut the {projects[2]} branch.",
            trigger_kind="event",
            event="release-cut",
            created_at="2026-06-19T09:00:00+00:00",
        ),
        Intention(
            id="prospective-done",
            content=f"Archive the {projects[0]} audit.",
            trigger_kind="at",
            due_at="2026-06-15T00:00:00+00:00",
            status="done",
            completed_at="2026-06-15T12:00:00+00:00",
            created_at="2026-06-10T09:00:00+00:00",
        ),
        Intention(
            id="prospective-cancelled",
            content=f"Cancel the {projects[1]} pilot.",
            trigger_kind="at",
            due_at="2026-06-25T00:00:00+00:00",
            status="cancelled",
            created_at="2026-06-12T09:00:00+00:00",
        ),
    )


def evaluate_prospective(seed: int = DEFAULT_SEED) -> Dict[str, Any]:
    """The prospective slice: the pure functions over the seeded intentions.

    The gold due set is the three pending time-triggered intentions due at or
    before the pinned instant; the gold event match is the single pending
    event-triggered intention carrying the queried event. Completion
    idempotence is measured twice -- once on the already-done intention (its
    original ``completed_at`` must survive) and once on a fresh pending one
    (the stamp must be the injected ``now`` and survive a second completion).
    Determinism is measured over two insertion orders and two builds: every
    result must be identical. All five metrics are exact over this scenario.
    """
    intentions = build_prospective_intentions(seed)
    now = NOW_ISO
    due = due_intentions(intentions, now=now)
    upcoming = upcoming_intentions(intentions, now=now)
    triggered = trigger_event(intentions, PROSPECTIVE_EVENT, now=now)
    pending = pending_intentions(intentions)

    gold_due = {
        "prospective-due-past",
        "prospective-due-past-b",
        "prospective-due-exact",
    }
    expected_due_order = [
        "prospective-due-past",
        "prospective-due-past-b",
        "prospective-due-exact",
    ]
    due_ids = [item.id for item in due]
    due_recall = len(gold_due & set(due_ids)) / len(gold_due)
    due_precision = (
        len(gold_due & set(due_ids)) / len(due_ids) if due_ids else 0.0
    )

    event_pending = [
        item
        for item in intentions
        if item.status == "pending" and item.trigger_kind == "event"
    ]
    triggered_ids = {item.id for item in triggered}
    event_correct = sum(
        1
        for item in event_pending
        if (item.event == PROSPECTIVE_EVENT) == (item.id in triggered_ids)
    )
    event_trigger_accuracy = event_correct / len(event_pending)

    # Completion idempotence: the done intention keeps its original stamp, and
    # a fresh completion stamps the injected now and survives a second call.
    first = complete_intention(intentions, "prospective-done", now=now)
    second = complete_intention(first, "prospective-done", now=now)
    done_by_id = {item.id: item for item in first}
    done_preserved = (
        first == second
        and done_by_id["prospective-done"].completed_at == "2026-06-15T12:00:00+00:00"
    )
    fresh = complete_intention(intentions, "prospective-due-future", now=now)
    fresh_again = complete_intention(fresh, "prospective-due-future", now=now)
    fresh_by_id = {item.id: item for item in fresh}
    stamp_preserved = (
        fresh == fresh_again
        and fresh_by_id["prospective-due-future"].status == "done"
        and fresh_by_id["prospective-due-future"].completed_at == now
    )
    completion_idempotence = done_preserved and stamp_preserved

    # Determinism: two insertion orders and two builds give the same results.
    reversed_order = tuple(reversed(intentions))
    determinism = (
        build_prospective_intentions(seed) == intentions
        and due_intentions(reversed_order, now=now) == due
        and trigger_event(reversed_order, PROSPECTIVE_EVENT, now=now) == triggered
        and pending_intentions(reversed_order) == pending
        and upcoming_intentions(reversed_order, now=now) == upcoming
    )

    rows = [
        {
            "id": item.id,
            "trigger_kind": item.trigger_kind,
            "status": item.status,
            "due_at": item.due_at,
            "expected_due": item.id in gold_due,
            "observed_due": item.id in set(due_ids),
        }
        for item in intentions
    ]
    return {
        "label": PROSPECTIVE_LABEL,
        "disclaimer": PROSPECTIVE_DISCLAIMER,
        "method": PROSPECTIVE_METHOD,
        "now": now,
        "intention_count": len(intentions),
        "metrics": {
            "due_recall": due_recall,
            "due_precision": due_precision,
            "event_trigger_accuracy": event_trigger_accuracy,
            "completion_idempotence": completion_idempotence,
            "determinism": determinism,
        },
        "gold_due_ids": sorted(gold_due),
        "due_ids": due_ids,
        "expected_due_order": expected_due_order,
        "event": PROSPECTIVE_EVENT,
        "triggered_ids": [item.id for item in triggered],
        "upcoming_ids": [item.id for item in upcoming],
        "rows": rows,
    }


# --- the procedural memory slice (T34) ------------------------------------------
#
# The "how to do it" surface of S7, measured on this scenario's own
# deterministic construction: seeded procedures with ordered steps and prior
# success/failure records, measured through src/memory_procedural's pure
# functions -- query selection under the documented total order, success-rate
# arithmetic, outcome recording and determinism. Every metric is exact
# arithmetic over the seeded procedures -- no quality claim (S4), no
# result-contract key added (S3), and the slice is our own scenario, not
# LongMemEval (S17/S18).

# The seeded queries and the gold procedure each one selects: part of the
# slice's structure, seed-independent.
PROCEDURAL_QUERIES: Tuple[Tuple[str, str], ...] = (
    ("deploy rollback", "procedural-deploy-rollback"),
    ("database migration", "procedural-db-migrate"),
)

# The seeded counters' pinned success rates, one per procedure id.
PROCEDURAL_EXPECTED_RATES: Dict[str, float] = {
    "procedural-deploy-rollback": 8 / 9,
    "procedural-deploy-canary": 1 / 5,
    "procedural-db-migrate": 1.0,
    "procedural-cache-warm": 0.5,
    "procedural-log-rotate": 0.0,
    "procedural-backup-verify": 0.5,
}

PROCEDURAL_LABEL = (
    "own deterministic scenario procedural slice (T34/S7): procedure records "
    "with ordered steps and success feedback, measured through "
    "src/memory_procedural's pure functions. Deterministic scenario metrics, "
    "not a quality claim; not LongMemEval (S17), and no comparative "
    "percentage claim against any benchmark (S18)."
)

PROCEDURAL_DISCLAIMER = (
    "Deterministic scenario metrics, not a quality claim: every number here "
    "is exact arithmetic over this scenario's own seeded procedures, "
    "measured through the shipped module's pure functions."
)

PROCEDURAL_METHOD = (
    "src/memory_procedural pure functions over the seeded procedures: "
    "rank_procedures (keyword overlap over name/tags/step instructions, "
    "tokenised with the bench keyword baseline's convention; total order "
    "overlap desc, success_rate desc, id asc), success_rate "
    "(successes/(successes+failures), 0.0 with no trials) and "
    "record_outcome (one trial bumps one counter and stamps the injected "
    "now). The clock is injected: now is the scenario's pinned NOW_ISO. "
    "Offline, stdlib only, deterministic per seed."
)


def build_procedural_procedures(seed: int = DEFAULT_SEED) -> Tuple[Procedure, ...]:
    """The slice's seeded procedures: the structure is fixed, the names are seeded.

    Six procedures covering the measured space -- a high-success rollback
    procedure and a low-success canary procedure that both carry the "deploy"
    token (the selection tie-break), a perfect-rate migration procedure, a
    half-rate cache procedure, a never-tried logging procedure (the 0.0
    success-rate boundary) and a half-rate backup procedure. Only the name
    tokens come from the seed's stream (a separate ``random.Random(seed)``
    stream from ``build_scenario``'s and ``build_prospective_intentions``'s,
    so both are untouched); ids, steps, tags and counters are fixed, so every
    metric is seed-independent.
    """
    rng = random.Random(seed)
    projects = rng.sample(PROJECT_POOL, 3)
    return (
        Procedure(
            id="procedural-deploy-rollback",
            name=f"Roll back the {projects[0]} deploy",
            tags=("deploy", "rollback"),
            steps=(
                Step(1, f"Freeze traffic to {projects[0]}.", tool="traffic"),
                Step(2, "Restore the previous deploy image.", tool="deploy"),
                Step(3, "Verify the rollback health probes.", tool="health"),
            ),
            created_at="2026-06-01T09:00:00+00:00",
            successes=8,
            failures=1,
        ),
        Procedure(
            id="procedural-deploy-canary",
            name=f"Canary the {projects[1]} deploy",
            tags=("deploy", "canary"),
            steps=(
                Step(1, f"Shift a small share of traffic to {projects[1]}."),
                Step(2, "Watch the canary error budget."),
            ),
            created_at="2026-06-02T09:00:00+00:00",
            successes=1,
            failures=4,
        ),
        Procedure(
            id="procedural-db-migrate",
            name=f"Migrate the {projects[2]} database",
            tags=("database", "migration"),
            steps=(
                Step(1, "Snapshot the database before migrating."),
                Step(2, "Run the migration and verify the row counts."),
            ),
            created_at="2026-06-03T09:00:00+00:00",
            successes=5,
            failures=0,
        ),
        Procedure(
            id="procedural-cache-warm",
            name=f"Warm the {projects[0]} cache",
            tags=("cache",),
            steps=(
                Step(1, f"Prime the {projects[0]} cache from the store."),
            ),
            created_at="2026-06-04T09:00:00+00:00",
            successes=2,
            failures=2,
        ),
        Procedure(
            id="procedural-log-rotate",
            name=f"Rotate the {projects[1]} service logs",
            tags=("logging",),
            steps=(
                Step(1, "Compress and ship yesterday's logs."),
            ),
            created_at="2026-06-05T09:00:00+00:00",
            successes=0,
            failures=0,
        ),
        Procedure(
            id="procedural-backup-verify",
            name=f"Verify the {projects[2]} backup",
            tags=("backup",),
            steps=(
                Step(1, "Restore the backup into the sandbox."),
                Step(2, "Check the restored rows against the manifest."),
            ),
            created_at="2026-06-06T09:00:00+00:00",
            successes=3,
            failures=3,
        ),
    )


def evaluate_procedural(seed: int = DEFAULT_SEED) -> Dict[str, Any]:
    """The procedural slice: the pure functions over the seeded procedures.

    Selection: each seeded query carries the tokens of exactly one procedure's
    name/tags/steps, and the documented total order (overlap desc,
    success_rate desc, id asc) must put that gold procedure on top -- the full
    ranked order is reported so the tie-breaks are auditable. Success-rate
    correctness: ``success_rate`` must equal the seeded counters' pinned ratio
    for every procedure, including the never-tried 0.0 boundary. Outcome
    recording: one success and one failure each bump exactly one counter and
    stamp the injected ``now``, leaving the original tuple untouched.
    Determinism: two builds and two insertion orders give identical results.
    All four metrics are exact over this scenario.
    """
    procedures = build_procedural_procedures(seed)
    now = NOW_ISO

    # Selection: the top of the ranking must be each query's gold procedure.
    query_rows: List[Dict[str, Any]] = []
    selection_correct = 0
    for query, gold_id in PROCEDURAL_QUERIES:
        ranked = rank_procedures(procedures, query=query)
        ranked_ids = [procedure.id for procedure in ranked]
        query_rows.append(
            {"query": query, "gold_id": gold_id, "ranked_ids": ranked_ids}
        )
        if ranked and ranked[0].id == gold_id:
            selection_correct += 1
    selection_accuracy = selection_correct / len(PROCEDURAL_QUERIES)

    # Success-rate correctness: the pure function against the pinned ratios.
    rate_correct = 0
    for procedure in procedures:
        if success_rate(procedure) == PROCEDURAL_EXPECTED_RATES[procedure.id]:
            rate_correct += 1
    success_rate_accuracy = rate_correct / len(procedures)

    # Outcome recording: one success and one failure at the injected now, and
    # the original tuple must be untouched by both.
    after_success = record_outcome(
        procedures, "procedural-deploy-canary", success=True, now=now
    )
    after_failure = record_outcome(
        after_success, "procedural-deploy-rollback", success=False, now=now
    )
    recorded = {procedure.id: procedure for procedure in after_failure}
    original = {procedure.id: procedure for procedure in procedures}
    outcome_recorded = (
        recorded["procedural-deploy-canary"].successes == 2
        and recorded["procedural-deploy-canary"].failures == 4
        and recorded["procedural-deploy-canary"].last_outcome_at == now
        and recorded["procedural-deploy-rollback"].successes == 8
        and recorded["procedural-deploy-rollback"].failures == 2
        and recorded["procedural-deploy-rollback"].last_outcome_at == now
        and original["procedural-deploy-canary"].successes == 1
        and original["procedural-deploy-canary"].last_outcome_at is None
        and original["procedural-deploy-rollback"].failures == 1
        and original["procedural-deploy-rollback"].last_outcome_at is None
    )

    # Determinism: two builds and two insertion orders give the same results.
    reversed_order = tuple(reversed(procedures))
    determinism = build_procedural_procedures(seed) == procedures
    for query, _gold_id in PROCEDURAL_QUERIES:
        determinism = determinism and rank_procedures(
            reversed_order, query=query
        ) == rank_procedures(procedures, query=query)
    forward_outcome = {
        procedure.id: procedure
        for procedure in record_outcome(
            procedures, "procedural-deploy-canary", success=True, now=now
        )
    }
    reversed_outcome = {
        procedure.id: procedure
        for procedure in record_outcome(
            reversed_order, "procedural-deploy-canary", success=True, now=now
        )
    }
    determinism = determinism and forward_outcome == reversed_outcome

    rows = [
        {
            "id": procedure.id,
            "name": procedure.name,
            "tags": list(procedure.tags),
            "successes": procedure.successes,
            "failures": procedure.failures,
            "success_rate": success_rate(procedure),
            "expected_success_rate": PROCEDURAL_EXPECTED_RATES[procedure.id],
        }
        for procedure in procedures
    ]
    return {
        "label": PROCEDURAL_LABEL,
        "disclaimer": PROCEDURAL_DISCLAIMER,
        "method": PROCEDURAL_METHOD,
        "now": now,
        "procedure_count": len(procedures),
        "metrics": {
            "selection_accuracy": selection_accuracy,
            "success_rate_accuracy": success_rate_accuracy,
            "outcome_recorded": outcome_recorded,
            "determinism": determinism,
        },
        "queries": query_rows,
        "rows": rows,
    }


# --- the retention memory slice (T35) --------------------------------------------------
#
# The adaptive forgetting/retention surface of S8, measured on this scenario's
# own deterministic construction: seeded items covering the whole policy space
# -- fresh high-salience, old unused, recently accessed despite age,
# invalidated and already archived -- measured through src/memory_retention's
# pure functions: the decay score, the retain/archive classification and the
# append-only archival that is the forgetting mechanism (physical deletion is
# never performed). Every metric is exact arithmetic over the seeded items --
# no quality claim (S4), no result-contract key added (S3), and the slice is
# our own scenario, not LongMemEval (S17/S18).

# The policy threshold the classification reads: part of the slice's
# structure, seed-independent.
RETENTION_THRESHOLD = 0.5

RETENTION_LABEL = (
    "own deterministic scenario retention slice (T35/S8): adaptive "
    "forgetting and retention policy -- append-only archival and validity, "
    "never physical deletion -- measured through src/memory_retention's pure "
    "functions. Deterministic scenario metrics, not a quality claim; not "
    "LongMemEval (S17), and no comparative percentage claim against any "
    "benchmark (S18)."
)

RETENTION_DISCLAIMER = (
    "Deterministic scenario metrics, not a quality claim: every number here "
    "is exact arithmetic over this scenario's own seeded retention items, "
    "measured through the shipped module's pure functions."
)

RETENTION_METHOD = (
    "src/memory_retention pure functions over the seeded items: "
    "retention_score (Ebbinghaus decay from the last evidence instant, "
    "boosted by access count and salience, clamped to [0.0, 1.0]; invalidated "
    "items score 0.0), classify_retention (score >= threshold retains, the "
    "rest are archive candidates; total order score desc then id asc) and "
    "archive_items (append-only: stamps archived_at, preserves every other "
    "field verbatim, never drops an id, idempotent). The clock is injected: "
    "now is the scenario's pinned NOW_ISO. Offline, stdlib only, "
    "deterministic per seed."
)


def build_retention_items(seed: int = DEFAULT_SEED) -> Tuple[RetentionItem, ...]:
    """The slice's seeded items: the structure is fixed, the names are seeded.

    Five items covering the whole policy space -- a fresh high-salience item
    (retained), an old unused item (an archive candidate), a recently
    accessed item whose creation is old but whose last evidence instant is
    recent (retained despite the age), an invalidated item (the validity
    surface: scored 0.0, archived) and an already-archived item (the
    passthrough: excluded from the classification, its original stamp kept).
    Only the content names come from the seed's stream (a separate
    ``random.Random(seed)`` stream from ``build_scenario``'s, the prospective
    and procedural builders', so all three are untouched); ids, instants,
    counters, salience and flags are fixed, so every metric is seed-independent.
    """
    rng = random.Random(seed)
    projects = rng.sample(PROJECT_POOL, 3)
    return (
        RetentionItem(
            id="retention-fresh-salient",
            content=f"Record the {projects[0]} onboarding decision.",
            created_at="2026-07-12T09:00:00+00:00",
            access_count=2,
            salience=1.0,
        ),
        RetentionItem(
            id="retention-old-unused",
            content=f"Note the {projects[1]} capacity plan.",
            created_at="2026-01-20T09:00:00+00:00",
            access_count=0,
            salience=0.0,
        ),
        RetentionItem(
            id="retention-recently-accessed",
            content=f"Recall the {projects[2]} incident timeline.",
            created_at="2026-02-01T09:00:00+00:00",
            last_accessed_at="2026-07-14T12:00:00+00:00",
            access_count=5,
            salience=0.3,
        ),
        RetentionItem(
            id="retention-invalidated",
            content=f"Retire the {projects[0]} credential rotation.",
            created_at="2026-07-10T09:00:00+00:00",
            salience=1.0,
            invalidated=True,
        ),
        RetentionItem(
            id="retention-already-archived",
            content=f"Archive the {projects[1]} audit trail.",
            created_at="2026-03-01T09:00:00+00:00",
            access_count=1,
            archived_at="2026-06-01T00:00:00+00:00",
        ),
    )


def evaluate_retention(seed: int = DEFAULT_SEED) -> Dict[str, Any]:
    """The retention slice: the pure functions over the seeded items.

    Classification: the gold decisions are the documented rule -- the fresh
    high-salience item and the recently accessed one retain, the old unused
    and the invalidated one are archive candidates, the already-archived item
    is a passthrough excluded from the classification. Archival is measured
    append-only: archiving the gold archive ids at the pinned instant stamps
    ``archived_at``, preserves every other field verbatim, never drops an id,
    keeps the already-archived item's original stamp and is idempotent under a
    re-archive. Determinism is measured over two insertion orders and two
    builds: every result must be identical. All six metrics are exact over
    this scenario.
    """
    items = build_retention_items(seed)
    now = NOW_ISO
    retained, archive_candidates = classify_retention(
        items, now=now, threshold=RETENTION_THRESHOLD
    )

    gold_retain = {"retention-fresh-salient", "retention-recently-accessed"}
    gold_archive = {"retention-old-unused", "retention-invalidated"}
    retained_ids = [item.id for item in retained]
    archive_candidate_ids = [item.id for item in archive_candidates]

    # Decision accuracy: every classified (active) item's observed decision
    # must equal its gold one.
    classified = gold_retain | gold_archive
    decision_correct = sum(
        1
        for item_id in classified
        if (item_id in gold_retain) == (item_id in set(retained_ids))
    )
    retention_decision_accuracy = decision_correct / len(classified)

    # Archive recall/precision over the active items' observed archive set.
    observed_archive = set(archive_candidate_ids)
    archived_recall = len(gold_archive & observed_archive) / len(gold_archive)
    archived_precision = (
        len(gold_archive & observed_archive) / len(observed_archive)
        if observed_archive
        else 0.0
    )

    # Append-only archival of the gold archive ids at the pinned instant.
    archived = archive_items(items, tuple(sorted(gold_archive)), now=now)
    archived_by_id = {item.id: item for item in archived}
    original_by_id = {item.id: item for item in items}
    no_item_deleted = (
        len(archived) == len(items)
        and set(archived_by_id) == set(original_by_id)
    )
    preserves_fields = True
    for item_id in gold_archive:
        before = original_by_id[item_id]
        after = archived_by_id[item_id]
        preserves_fields = preserves_fields and (
            after.archived_at == now
            and after.content == before.content
            and after.created_at == before.created_at
            and after.last_accessed_at == before.last_accessed_at
            and after.access_count == before.access_count
            and after.salience == before.salience
            and after.invalidated == before.invalidated
            and after.scope == before.scope
        )
    # Passthrough: the already-archived item keeps its original stamp, and a
    # re-archive at a later instant is idempotent.
    passthrough = (
        archived_by_id["retention-already-archived"].archived_at
        == "2026-06-01T00:00:00+00:00"
    )
    re_archived = archive_items(
        archived, ("retention-already-archived",), now="2026-07-16T00:00:00+00:00"
    )
    archive_preserves_fields = preserves_fields and passthrough and re_archived == archived

    # Determinism: two builds and two insertion orders give the same results.
    reversed_order = tuple(reversed(items))
    retained_r, archive_r = classify_retention(
        reversed_order, now=now, threshold=RETENTION_THRESHOLD
    )
    archived_r = archive_items(reversed_order, tuple(sorted(gold_archive)), now=now)
    determinism = (
        build_retention_items(seed) == items
        and (retained_r, archive_r) == (retained, archive_candidates)
        and {item.id: item for item in archived_r} == archived_by_id
    )

    retained_set = set(retained_ids)
    rows: List[Dict[str, Any]] = []
    for item in items:
        if item.archived_at is not None:
            expected = "passthrough"
        elif item.id in gold_retain:
            expected = "retain"
        else:
            expected = "archive"
        if item.archived_at is not None:
            observed = "passthrough"
        elif item.id in retained_set:
            observed = "retain"
        else:
            observed = "archive"
        rows.append(
            {
                "id": item.id,
                "created_at": item.created_at,
                "last_accessed_at": item.last_accessed_at,
                "access_count": item.access_count,
                "salience": item.salience,
                "invalidated": item.invalidated,
                "archived_at": item.archived_at,
                "retention_score": retention_score(item, now=now),
                "expected_decision": expected,
                "observed_decision": observed,
            }
        )
    return {
        "label": RETENTION_LABEL,
        "disclaimer": RETENTION_DISCLAIMER,
        "method": RETENTION_METHOD,
        "now": now,
        "threshold": RETENTION_THRESHOLD,
        "half_life_days": DEFAULT_HALF_LIFE_DAYS,
        "item_count": len(items),
        "metrics": {
            "retention_decision_accuracy": retention_decision_accuracy,
            "archived_recall": archived_recall,
            "archived_precision": archived_precision,
            "archive_preserves_fields": archive_preserves_fields,
            "no_item_deleted": no_item_deleted,
            "determinism": determinism,
        },
        "gold_retain_ids": sorted(gold_retain),
        "gold_archive_ids": sorted(gold_archive),
        "retained_ids": retained_ids,
        "archive_candidate_ids": archive_candidate_ids,
        "rows": rows,
    }


# --- the activation memory slice (T36) --------------------------------------------------
#
# The spreading-activation/priming surface of S9, measured on this scenario's
# own deterministic construction: a seeded small relation graph over the
# scenario's document ids -- a chain (current -> obsolete), a branch edge and
# one edge invalidated before the pinned instant -- measured through
# src/memory_activation's pure functions at the pinned instant. Every metric
# is exact arithmetic over the seeded graph -- no quality claim (S4), no
# result-contract key added (S3), and the slice is our own scenario, not
# LongMemEval (S17/S18).

# The fixed instants of the slice's edges, relative to the pinned NOW_ISO
# (2026-07-15T00:00:00+00:00): the valid edges start five days before now
# (a 5/30 half-life age), and the invalidated edge closes three days before
# now -- inside the validity window, so it is never traversed.
ACTIVATION_EDGE_VALID_FROM = "2026-07-10T00:00:00+00:00"
ACTIVATION_INVALIDED_AT = "2026-07-12T00:00:00+00:00"

# The fixed edge weights: the supersedes edge of each chain is the heaviest
# valid edge of its seed's adjacency (the gold top-1), the mentions branch is
# lighter, the invalidated contradicts edge is the heaviest of all (it would
# win on weight alone if the validity window did not exclude it), and the
# two-hop precedes edge sits between them.
ACTIVATION_SUPERSEDES_WEIGHT = 0.9
ACTIVATION_MENTIONS_WEIGHT = 0.6
ACTIVATION_INVALIDATED_WEIGHT = 1.0
ACTIVATION_PRECEDES_WEIGHT = 0.8

ACTIVATION_LABEL = (
    "own deterministic scenario activation slice (T36/S9): spreading "
    "activation and priming -- per-hop decay and time decay over the "
    "scenario's own MemoryGraph relations -- measured through "
    "src/memory_activation's pure functions. Deterministic scenario metrics, "
    "not a quality claim; not LongMemEval (S17), and no comparative "
    "percentage claim against any benchmark (S18)."
)

ACTIVATION_DISCLAIMER = (
    "Deterministic scenario metrics, not a quality claim: every number here "
    "is exact arithmetic over this scenario's own seeded relation graph, "
    "measured through the shipped module's pure functions at the pinned "
    "instant."
)

ACTIVATION_METHOD = (
    "src/memory_activation pure functions over the seeded relations: "
    "spread_activation (seeds at 1.0; each hop multiplies the parent "
    "activation by decay_per_hop x edge weight x 0.5^(age_days/half_life_days) "
    "from the edge's valid_from; edges with invalid_at <= now are never "
    "traversed; the §5.5 budget constants per_fact=3, total_factor=2 and "
    "min_weight=0.5 gate every hop) and top_activated (score desc, id asc). "
    "The clock is injected: now is the scenario's pinned NOW_ISO. Offline, "
    "stdlib only, deterministic per seed."
)


def build_activation_graph(seed: int = DEFAULT_SEED) -> Tuple[Relation, ...]:
    """The slice's seeded relation graph: the structure is fixed, the titles seeded.

    Sixteen relations over the scenario's own document ids -- four per chain
    query: the ``supersedes`` edge back to the query's obsolete fact (the gold
    nearest neighbour, the heaviest valid edge of the seed's adjacency), a
    ``mentions`` branch edge to a distinct neutral fact of the scenario (one
    per chain, so the four chains never cross-talk), a ``contradicts`` edge to
    the unknown-pair fact invalidated before the pinned instant (never
    traversed), and a two-hop ``precedes`` edge from the obsolete fact to the
    session-1 filler note. The relation structure (ids, kinds, weights,
    instants) is seed-independent -- every metric is exact -- while the
    document titles the rows carry come from the scenario's seed.
    """
    scenario = build_scenario(seed)
    pairs_by_family = {pair["family"]: pair for pair in scenario["pairs"]}
    invalidated_target = pairs_by_family["unknown"]["earlier_id"]
    filler_id = next(
        doc["id"]
        for doc in scenario["documents"]
        if doc["session"] == 1 and not doc["scope"]
    )
    # One distinct branch fact per chain, drawn from the scenario's own
    # families: a shared branch node would cross-link the four chains and leak
    # other chains' facts into one seed's activation map.
    branch_ids = (
        pairs_by_family["contradiction"]["earlier_id"],
        pairs_by_family["duplicate"]["earlier_id"],
        pairs_by_family["complementary"]["earlier_id"],
        pairs_by_family["complementary"]["later_id"],
    )
    relations: List[Relation] = []
    for query, branch_id in zip(scenario["queries"], branch_ids):
        current_id = query["relevant_ids"][0]
        obsolete_id = query["obsolete_ids"][0]
        relations.append(
            Relation(
                src_id=current_id,
                dst_id=obsolete_id,
                kind="supersedes",
                weight=ACTIVATION_SUPERSEDES_WEIGHT,
                valid_from=ACTIVATION_EDGE_VALID_FROM,
            )
        )
        relations.append(
            Relation(
                src_id=current_id,
                dst_id=branch_id,
                kind="mentions",
                weight=ACTIVATION_MENTIONS_WEIGHT,
                valid_from=ACTIVATION_EDGE_VALID_FROM,
            )
        )
        relations.append(
            Relation(
                src_id=current_id,
                dst_id=invalidated_target,
                kind="contradicts",
                weight=ACTIVATION_INVALIDATED_WEIGHT,
                valid_from=ACTIVATION_EDGE_VALID_FROM,
                invalid_at=ACTIVATION_INVALIDED_AT,
            )
        )
        relations.append(
            Relation(
                src_id=obsolete_id,
                dst_id=filler_id,
                kind="precedes",
                weight=ACTIVATION_PRECEDES_WEIGHT,
                valid_from=ACTIVATION_EDGE_VALID_FROM,
            )
        )
    return tuple(relations)


def evaluate_activation(seed: int = DEFAULT_SEED) -> Dict[str, Any]:
    """The activation slice: the pure functions over the seeded relation graph.

    Nearest-neighbour amplification: each chain query's seed is its current
    fact and the gold top-1 is the superseded fact -- the heaviest valid edge
    of the seed's adjacency, so the strongest path wins under the documented
    decay. The contradicts edge invalidated before the pinned instant must
    never appear in any activation map. The §5.5 budget is respected: the
    additions stay inside ``hops * total_factor * len(seeds)`` (the module's
    per-hop budget, asserted as exact data in the rows). Determinism is
    measured over two insertion orders: the reversed relation tuple must give
    identical maps. All four metrics are exact over this scenario.
    """
    scenario = build_scenario(seed)
    docs = _docs_by_id(scenario)
    pairs_by_family = {pair["family"]: pair for pair in scenario["pairs"]}
    invalidated_target = pairs_by_family["unknown"]["earlier_id"]
    relations = build_activation_graph(seed)
    reversed_relations = tuple(reversed(relations))
    now = NOW_ISO

    top1_correct = 0
    invalidated_excluded = True
    budget_respected = True
    determinism = True
    rows: List[Dict[str, Any]] = []
    # The module's documented defaults, stated as data for the budget bound.
    hops = 2
    budget_per_seed = EXPANSION_TOTAL_FACTOR
    for query in scenario["queries"]:
        seed_id = query["relevant_ids"][0]
        gold_id = query["obsolete_ids"][0]
        scores = spread_activation(relations, [seed_id], now=now)
        # The top-1 is read over the activated neighbours: the seed itself is
        # the query's starting point, not a candidate for nearest-neighbour
        # amplification.
        neighbours = {key: value for key, value in scores.items() if key != seed_id}
        top = top_activated(neighbours, limit=1)
        top1_id = top[0][0] if top else None
        correct = top1_id == gold_id
        top1_correct += 1 if correct else 0
        if invalidated_target in scores:
            invalidated_excluded = False
        additions = len(scores) - 1
        if additions > hops * budget_per_seed:
            budget_respected = False
        scores_reversed = spread_activation(reversed_relations, [seed_id], now=now)
        if scores_reversed != scores:
            determinism = False
        rows.append(
            {
                "seed_id": seed_id,
                "seed_title": docs[seed_id].get("title", ""),
                "gold_id": gold_id,
                "top1_id": top1_id,
                "top1_correct": correct,
                "additions": additions,
                "activation": dict(sorted(scores.items())),
            }
        )
    return {
        "label": ACTIVATION_LABEL,
        "disclaimer": ACTIVATION_DISCLAIMER,
        "method": ACTIVATION_METHOD,
        "now": now,
        "seed_count": len(scenario["queries"]),
        "relation_count": len(relations),
        "metrics": {
            "top1_accuracy": top1_correct / len(scenario["queries"]),
            "invalidated_excluded": invalidated_excluded,
            "budget_respected": budget_respected,
            "determinism": determinism,
        },
        "rows": rows,
    }


# --- the schema memory slice (T37) --------------------------------------------------
#
# The schema/generalization surface of S10, measured on this scenario's own
# deterministic construction: seeded episodes in two tag groups -- one at the
# support boundary, one below -- plus an untagged episode, measured through
# src/memory_schema's pure functions: the derived schema count and topics, the
# gist coverage and the compression ratio. Every metric is exact arithmetic
# over the seeded episodes -- no quality claim (S4), no result-contract key
# added (S3), and the slice is our own scenario, not LongMemEval (S17/S18).
# The extraction is deterministic over explicit structured fields: no LLM, no
# inference engine, explicit curation only, and nothing on the default
# retrieval path.

SCHEMA_LABEL = (
    "own deterministic scenario schema slice (T37/S10): deterministic "
    "episode-to-schema gist extraction -- compression vs coverage -- measured "
    "through src/memory_schema's pure functions. Deterministic scenario "
    "metrics, not a quality claim; not LongMemEval (S17), and no comparative "
    "percentage claim against any benchmark (S18)."
)

SCHEMA_DISCLAIMER = (
    "Deterministic scenario metrics, not a quality claim: every number here "
    "is exact arithmetic over this scenario's own seeded episodes, measured "
    "through the shipped module's pure functions. The extraction is "
    "deterministic over explicit structured fields -- no LLM, no inference "
    "engine, explicit curation only."
)

SCHEMA_METHOD = (
    "src/memory_schema pure functions over the seeded episodes: "
    "derive_schemas (episodes grouped by tag slug, groups below min_support "
    "skipped, untagged episodes skipped, gist tokens by frequency desc then "
    "first-seen over id-ordered members, limited by max_gist_tokens), "
    "gist_coverage (source content token occurrences covered by the gist) and "
    "compression_ratio (schema tokens / episode tokens). Offline, stdlib "
    "only, deterministic per seed."
)

# The shared sentence of the deployment group: every member carries the same
# words but its own seeded project name, so the group's shared tokens and the
# per-member tokens are fixed by the structure, not by the seed.
_SCHEMA_DEPLOY_TEMPLATE = (
    "The {project} deployment runbook was reviewed by the platform team."
)


def build_schema_episodes(seed: int = DEFAULT_SEED) -> Tuple[Observation, ...]:
    """The slice's seeded episodes: the structure is fixed, the names are seeded.

    Five episodes: three in the ``deployment`` tag group (above the
    ``min_support`` boundary), one in the ``monitoring`` tag group (below the
    boundary -- skipped) and one untagged episode (skipped: the documented
    bucket rule). Only the content names come from the seed's stream (a
    separate ``random.Random(seed)`` stream from ``build_scenario``'s, the
    prospective, procedural, retention and activation builders', so all of
    those are untouched); ids and tags are fixed, so every metric is
    seed-independent.
    """
    rng = random.Random(seed)
    projects = rng.sample(PROJECT_POOL, 4)
    return (
        Observation(
            id="schema-ep-deploy-1",
            title="Deployment runbook review",
            content=_SCHEMA_DEPLOY_TEMPLATE.format(project=projects[0]),
            tags=("deployment",),
        ),
        Observation(
            id="schema-ep-deploy-2",
            title="Deployment runbook review",
            content=_SCHEMA_DEPLOY_TEMPLATE.format(project=projects[1]),
            tags=("deployment",),
        ),
        Observation(
            id="schema-ep-deploy-3",
            title="Deployment runbook review",
            content=_SCHEMA_DEPLOY_TEMPLATE.format(project=projects[2]),
            tags=("deployment",),
        ),
        Observation(
            id="schema-ep-monitor-1",
            title="Monitoring dashboard audit",
            content=f"The {projects[3]} monitoring dashboard was audited by the ops team.",
            tags=("monitoring",),
        ),
        Observation(
            id="schema-ep-untagged",
            title="Ops runbook note",
            content=f"The {projects[3]} ops runbook was updated by the platform team.",
            tags=(),
        ),
    )


def evaluate_schema(seed: int = DEFAULT_SEED) -> Dict[str, Any]:
    """The schema slice: the pure functions over the seeded episodes.

    The deployment group derives one schema (its three episodes meet
    ``min_support=2``); the monitoring group is below the boundary and the
    untagged episode is skipped. Coverage and compression are exact over the
    seeded episodes: the gist carries the group's shared tokens plus the first
    member's seeded project name, so the measured numbers are the honest
    trade-off of the construction -- stated priors, not tuned. Determinism is
    measured over two insertion orders and a rebuild.
    """
    episodes = build_schema_episodes(seed)
    schemas = derive_schemas(episodes)
    coverage = gist_coverage_all(episodes, schemas)
    reversed_episodes = tuple(reversed(episodes))
    determinism = (
        derive_schemas(reversed_episodes) == schemas
        and build_schema_episodes(seed) == episodes
    )
    rows: List[Dict[str, Any]] = []
    for schema, schema_coverage in zip(schemas, coverage):
        rows.append(
            {
                "id": schema.id,
                "topic": schema.topic,
                "gist": schema.gist,
                "source_ids": list(schema.source_ids),
                "tags": list(schema.tags),
                "token_count": schema.token_count,
                "coverage": schema_coverage,
                "compression_ratio": compression_ratio(episodes, schema),
            }
        )
    return {
        "label": SCHEMA_LABEL,
        "disclaimer": SCHEMA_DISCLAIMER,
        "method": SCHEMA_METHOD,
        "min_support": DEFAULT_MIN_SUPPORT,
        "max_gist_tokens": DEFAULT_MAX_GIST_TOKENS,
        "episode_count": len(episodes),
        "topics": [schema.topic for schema in schemas],
        "metrics": {
            "schema_count": len(schemas),
            "gist_coverage": sum(coverage) / len(coverage) if coverage else 0.0,
            "compression_ratio": (
                sum(row["compression_ratio"] for row in rows) / len(rows)
                if rows
                else 0.0
            ),
            "determinism": determinism,
        },
        "rows": rows,
    }


# --- the transactive memory slice (T38) --------------------------------------------------
#
# The transactive (who-knows-what) surface of S11, measured on this scenario's
# own deterministic construction: three seeded multi-agent records across the
# existing scopes -- two agents and one project, with overlapping and distinct
# topics -- indexed read-only through src/memory_transactive and queried with
# its pure functions. Every metric is exact arithmetic over the seeded records
# -- no quality claim (S4), no result-contract key added (S3), and the slice is
# our own scenario, not LongMemEval (S17/S18). The index is read-only and
# deterministic; authorisation stays the caller's existing scope filter, and
# nothing here sits on the default retrieval path.

TRANSACTIVE_LABEL = (
    "own deterministic scenario transactive slice (T38/S11): the "
    "who-knows-what index over the existing scopes -- topic/tag exact "
    "matches and keyword overlap measured through src/memory_transactive's "
    "pure functions over seeded multi-agent records. Deterministic scenario "
    "metrics, not a quality claim; not LongMemEval (S17), and no comparative "
    "percentage claim against any benchmark (S18)."
)

TRANSACTIVE_DISCLAIMER = (
    "Deterministic scenario metrics, not a quality claim: every number here "
    "is exact arithmetic over this scenario's own seeded multi-agent records, "
    "measured through the shipped module's pure functions. The index is "
    "read-only and deterministic; authorisation stays the caller's existing "
    "scope filter."
)

TRANSACTIVE_METHOD = (
    "src/memory_transactive pure functions over the seeded records: "
    "build_index (records ordered by (owner, id); topic/tag slug maps with "
    "sorted owners), who_knows (topic exact +2 points, tag exact +1, one "
    "point per distinct overlapping query token, score = points/4 capped at "
    "1.0, owner = strongest record, ties by owner asc) and the scope_kind "
    "filter. The index carries no time: there is no pinned instant to read. "
    "Offline, stdlib only, deterministic per seed."
)


def build_transactive_records(seed: int = DEFAULT_SEED) -> Tuple[KnowsRecord, ...]:
    """The slice's seeded records: the structure is fixed, the owners are seeded.

    Three records across two scope kinds: two agents (one on ``deployment``,
    one on ``monitoring``) and one project whose topics overlap both -- the
    overlapping/distinct construction the who-knows-what question needs. Only
    the owner names and the content names come from the seed's stream (a
    separate ``random.Random(seed)`` stream from ``build_scenario``'s, the
    prospective, procedural, retention, activation and schema builders', so
    all of those are untouched); ids, scope kinds, topics, tags and titles are
    fixed, so every metric is seed-independent.
    """
    rng = random.Random(seed)
    owners = rng.sample(PROJECT_POOL, 3)
    return (
        KnowsRecord(
            id="tx-knows-1",
            owner=owners[0],
            scope_kind="agent",
            topics=("deployment",),
            tags=("ops",),
            title="Deployment runbook review",
            content=f"The {owners[0]} deployment runbook was reviewed by the platform team.",
        ),
        KnowsRecord(
            id="tx-knows-2",
            owner=owners[1],
            scope_kind="agent",
            topics=("monitoring",),
            tags=("alerts",),
            title="Monitoring dashboard audit",
            content=f"The {owners[1]} monitoring dashboard was audited by the ops team.",
        ),
        KnowsRecord(
            id="tx-knows-3",
            owner=owners[2],
            scope_kind="project",
            topics=("deployment", "monitoring"),
            tags=("infra",),
            title="Project infra audit",
            content=f"The {owners[2]} project deployment dashboard and alerts were audited.",
        ),
    )


def evaluate_transactive(seed: int = DEFAULT_SEED) -> Dict[str, Any]:
    """The transactive slice: the pure functions over the seeded records.

    Five queries with a structural gold: two keyword-overlap questions with a
    unique winner, one scoped to the project kind (the filter must exclude the
    agents), one unfiltered tie between the first and third records -- the
    owner-asc tie-break is the documented gold there -- and one no-match query
    whose gold is the empty result. Determinism is measured over two insertion
    orders and a rebuild; the scope filter is checked against the records' own
    kinds. All three metrics are exact over this scenario.
    """
    records = build_transactive_records(seed)
    index = build_index(records)
    reversed_index = build_index(tuple(reversed(records)))
    owners = [record.owner for record in records]
    kind_by_owner = {record.owner: record.scope_kind for record in records}
    tie = sorted((owners[0], owners[2]))
    queries: Tuple[Tuple[str, Optional[str], Optional[str]], ...] = (
        # (query text, scope_kind filter, gold top-1 owner or None)
        ("deployment runbook", None, owners[0]),
        ("monitoring dashboard", None, owners[1]),
        ("deployment", "project", owners[2]),
        ("deployment", None, tie[0]),
        ("quarterly budget totals", None, None),
    )
    top1_correct = 0
    scope_filter_respected = True
    determinism = True
    rows: List[Dict[str, Any]] = []
    for text, scope_kind, gold in queries:
        measured = who_knows(index, text, scope_kind=scope_kind)
        if who_knows(reversed_index, text, scope_kind=scope_kind) != measured:
            determinism = False
        top1_id = measured[0][0] if measured else None
        correct = top1_id == gold
        top1_correct += 1 if correct else 0
        if scope_kind is not None:
            for owner, _score in measured:
                if kind_by_owner[owner] != scope_kind:
                    scope_filter_respected = False
        rows.append(
            {
                "query": text,
                "scope_kind": scope_kind,
                "gold": gold,
                "measured": [[owner, score] for owner, score in measured],
                "top1_id": top1_id,
                "top1_correct": correct,
                "scope_respected": scope_kind is None
                or all(
                    kind_by_owner[owner] == scope_kind for owner, _ in measured
                ),
            }
        )
    if build_transactive_records(seed) != records:
        determinism = False
    return {
        "label": TRANSACTIVE_LABEL,
        "disclaimer": TRANSACTIVE_DISCLAIMER,
        "method": TRANSACTIVE_METHOD,
        "record_count": len(records),
        "query_count": len(queries),
        "metrics": {
            "who_knows_top1_accuracy": top1_correct / len(queries),
            "scope_filter_respected": scope_filter_respected,
            "determinism": determinism,
        },
        "rows": rows,
    }


# --- the executive memory slice (T39) --------------------------------------------------
#
# The executive working-memory surface of S12 and the source-monitoring query
# of the metamemory family, measured on this scenario's own deterministic
# construction: the L0 ``WorkingMemoryAdapter``'s executive operations (update
# in place, inhibit/release as reversible suppression) over a seeded sequence,
# and ``MemoryManager.sources_for`` over a manager lifecycle (save ->
# consolidate -> update -> history). Every metric is exact arithmetic over the
# seeded construction -- no quality claim (S4), no result-contract key added
# (S3), and the slice is our own scenario, not LongMemEval (S17/S18).

# The working memory's fixed capacity: part of the slice's structure,
# seed-independent. Capacity 3 keeps every eviction victim observable.
EXECUTIVE_WORKING_CAPACITY = 3

EXECUTIVE_LABEL = (
    "own deterministic scenario executive slice (T39/S12): executive "
    "working-memory operations (update in place, inhibit/release as reversible "
    "suppression) over the L0 WorkingMemoryAdapter, and the source-monitoring "
    "query MemoryManager.sources_for over a manager lifecycle. Deterministic "
    "scenario metrics, not a quality claim; not LongMemEval (S17), and no "
    "comparative percentage claim against any benchmark (S18)."
)

EXECUTIVE_DISCLAIMER = (
    "Deterministic scenario metrics, not a quality claim: every number here "
    "is exact arithmetic over this scenario's own seeded working-memory "
    "sequence and manager lifecycle, measured through the shipped modules."
)

EXECUTIVE_METHOD = (
    "WorkingMemoryAdapter executive operations over the seeded sequence: "
    "write beyond capacity (LRU eviction; a read refreshes recency), update "
    "an existing item in place (position and LRU recency preserved, capacity "
    "unchanged), inhibit/release as reversible suppression (inhibited slots "
    "still count toward capacity and the eviction order) and a loud refusal "
    "on an evicted id; MemoryManager.sources_for/origin_chain over save -> "
    "consolidate -> update -> apply_reflection (the history retains the "
    "closed record), derived read-only from the ledger, provenance and "
    "history. The clocks are injected and pinned to the scenario's instants. "
    "Offline, stdlib only, deterministic per seed."
)


def build_executive_working_items(seed: int = DEFAULT_SEED) -> Tuple[Observation, ...]:
    """The slice's seeded working-memory items: the structure is fixed, the names seeded.

    Five items for the capacity-3 adapter: the sequence fills, updates two
    items in place (the oldest one's eviction proves the position was
    preserved; the other's read proves the content), overflows twice (the
    second victim proves the read refresh), inhibits and releases one item,
    and refuses an evicted id. Only the content names come from the seed's
    stream (a separate ``random.Random(seed)`` stream from ``build_scenario``'s
    and the other slice builders', so all of those are untouched); ids are
    fixed, so every metric is seed-independent.
    """
    rng = random.Random(seed)
    projects = rng.sample(PROJECT_POOL, 5)
    return tuple(
        Observation(
            id=f"executive-w{index + 1}",
            title=f"Working slot {index + 1}",
            content=f"Hold the {projects[index]} fact in working memory.",
            source="executive-slice",
        )
        for index in range(5)
    )


def _run_executive_working_sequence(seed: int) -> Dict[str, Any]:
    """One deterministic run of the executive working-memory sequence.

    The sequence's structure is fixed by the slice and every gold expectation
    is a literal of the construction; the observed values are the measured
    adapter state at each step, so the rows cannot drift from the evidence.
    One rule shapes the sequence: a ``read`` refreshes the entry's recency,
    so the position proof comes from the eviction victim (the updated oldest
    item is evicted first; a recency-refreshing update would have evicted a
    different item), and the content proof comes from a read of a different,
    still-stored updated item.
    """
    items = build_executive_working_items(seed)
    w1, w2, w3, w4, w5 = items
    working = WorkingMemoryAdapter(capacity=EXECUTIVE_WORKING_CAPACITY)
    rows: List[Dict[str, Any]] = []

    def record(step: int, item_id: str, action: str, expected: bool, observed: bool) -> None:
        rows.append(
            {"step": step, "id": item_id, "action": action,
             "expected": expected, "observed": observed}
        )

    # Step 1: fill the capacity.
    working.write([w1, w2, w3])
    capacity_respected = len(working) == EXECUTIVE_WORKING_CAPACITY
    record(1, w3.id, "fill-capacity", True, capacity_respected)

    # Step 2: update w1 -- the oldest entry -- in place, without reading it:
    # the eviction in step 4 is the observation that proves the position was
    # preserved (a recency-refreshing update would have made w2 the oldest).
    first_replacement = Observation(
        id=w1.id, title=w1.title, content=w1.content + " (updated in place).",
        source=w1.source,
    )
    working.update(w1.id, first_replacement)
    capacity_respected = (
        capacity_respected and len(working) == EXECUTIVE_WORKING_CAPACITY
    )
    record(2, w1.id, "update-oldest-in-place", True, capacity_respected)

    # Step 3: update w2 in place too -- its content is read in step 5, while
    # it is still stored.
    replacement = Observation(
        id=w2.id, title=w2.title, content=w2.content + " (updated in place).",
        source=w2.source,
    )
    working.update(w2.id, replacement)
    capacity_respected = (
        capacity_respected and len(working) == EXECUTIVE_WORKING_CAPACITY
    )
    record(3, w2.id, "update-second-in-place", True, capacity_respected)

    # Step 4: write w4 -- the overflow evicts the least-recently-used entry:
    # the updated w1, which kept its oldest position. A recency-refreshing
    # update would have evicted w2 instead, so this victim pins that the
    # update preserved position and capacity.
    working.write([w4])
    evicted_w1 = (
        working.read(w1.id) == ()
        and w1.id not in working.active_ids()
        and w2.id in working.active_ids()
        and len(working) == EXECUTIVE_WORKING_CAPACITY
    )
    capacity_respected = capacity_respected and evicted_w1
    record(4, w1.id, "overflow-evicts-updated-oldest", True, evicted_w1)

    # Step 5: the content check of the second update: the stored w2 is the
    # replacement, served verbatim. The read also refreshes w2's recency, so
    # the order becomes [w3, w4, w2] -- which step 6 reads.
    updated_ok = working.read(w2.id) == (replacement,)
    record(5, w2.id, "update-content-served", True, updated_ok)

    # Step 6: write w5 -- the overflow now evicts w3, the oldest: without the
    # step-5 refresh the oldest would still have been the updated w2, so this
    # victim pins that a read refreshes recency (the L0 adapter's documented
    # behaviour) and that the second overflow stayed inside capacity.
    working.write([w5])
    evicted_w3 = (
        working.read(w3.id) == ()
        and w3.id not in working.active_ids()
        and w2.id in working.active_ids()
        and len(working) == EXECUTIVE_WORKING_CAPACITY
    )
    capacity_respected = capacity_respected and evicted_w3
    lru_evicted_correctly = evicted_w1 and evicted_w3
    record(6, w3.id, "refreshed-oldest-survives-second-overflow", True, evicted_w3)

    # Step 7: inhibit w5 -- excluded from read and active_ids, but the slot
    # still counts toward capacity.
    working.inhibit(w5.id)
    inhibited_ok = (
        working.read(w5.id) == ()
        and w5.id not in working.active_ids()
        and len(working) == EXECUTIVE_WORKING_CAPACITY
    )
    record(7, w5.id, "inhibit-excludes-from-read", True, inhibited_ok)

    # Step 8: release w5 -- reversible suppression, not deletion: the item is
    # back exactly as it was.
    working.release(w5.id)
    released_ok = working.read(w5.id) == (w5,) and w5.id in working.active_ids()
    inhibit_reversible = inhibited_ok and released_ok
    record(8, w5.id, "release-restores", True, released_ok)

    # Step 9: inhibiting an evicted id refuses loudly -- inhibition applies
    # only to stored items; an evicted id is gone, never inhibited.
    refused = False
    try:
        working.inhibit(w1.id)
    except ValueError:
        refused = True
    evicted_not_inhibited = refused and w1.id not in working.active_ids()
    record(
        9, w1.id, "inhibit-evicted-refuses-loudly", True,
        refused and w1.id not in working.active_ids(),
    )

    return {
        "capacity": EXECUTIVE_WORKING_CAPACITY,
        "item_count": len(items),
        "rows": rows,
        "evicted_ids": [w1.id, w3.id],
        "final_active_ids": list(working.active_ids()),
        "capacity_respected": capacity_respected,
        "lru_evicted_correctly": lru_evicted_correctly,
        "update_in_place": updated_ok and evicted_w1,
        "inhibit_reversible": inhibit_reversible,
        "evicted_not_inhibited": evicted_not_inhibited,
    }


def evaluate_executive_working(seed: int = DEFAULT_SEED) -> Dict[str, Any]:
    """The working-memory half of the executive slice.

    The seeded sequence is run twice: same seed, same rows, same evictions,
    same final active ids and the same metrics, so determinism is measured,
    not assumed.
    """
    first = _run_executive_working_sequence(seed)
    second = _run_executive_working_sequence(seed)
    determinism = (
        build_executive_working_items(seed) == build_executive_working_items(seed)
        and all(first[key] == second[key] for key in first)
    )
    result = dict(first)
    result["determinism"] = determinism
    return result


def _run_executive_provenance(seed: int) -> Tuple[Tuple[SourceRecord, ...], Tuple[str, ...], Dict[str, int]]:
    """One deterministic run of the manager source-monitoring lifecycle.

    Save an episode, consolidate it into the durable layer, update the
    consolidated record, then supersede it through a reflection report so the
    history retains the closed record -- the save -> update -> history lifecycle
    the source-monitoring query reads. Returns the measured ``sources_for``
    tuple, the ``origin_chain`` and the apply counts.
    """
    rng = random.Random(seed)
    projects = rng.sample(PROJECT_POOL, 3)
    epoch = _now_epoch()
    tr0 = epoch - 3 * 86400
    tr1 = epoch - 2 * 86400
    tr2 = epoch - 86400
    clock = lambda: tr0  # noqa: E731 - the pinned instant of the slice
    episodic = EpisodicMemoryAdapter(clock=clock)
    long_term = ShortTermMemoryAdapter(ttl_seconds=10 ** 9, clock=clock)
    manager = MemoryManager(
        {"episodic": episodic, "long_term": long_term}, clock=clock
    )

    episode = Observation(
        id="executive-e1", title="episode",
        content=f"The {projects[0]} runbook was reviewed.",
        source="run-executive",
    )
    manager.save("episodic", [episode])
    manager.consolidate(["run-executive"])
    updated = Observation(
        id="run-executive", title="run-executive",
        content=f"The {projects[1]} runbook was revised.",
        source="run-executive", valid_from=_iso_of(tr1),
    )
    manager.update("long_term", "run-executive", updated)
    closed = Record(
        key="run-executive-obsolete", value=updated.content,
        subject="run-executive", timestamp=tr1,
        deprecated=True, superseded_by="run-executive", invalid_at=tr2,
    )
    superseding = Record(
        key="run-executive",
        value=f"The {projects[2]} runbook was finalized.",
        subject="run-executive", timestamp=tr2, episode_ids=(),
    )
    report = ReflectionReport(superseded=(ReflectionEntry(
        key="run-executive",
        candidate=CandidateRecord(key="run-executive", value=superseding.value),
        record=superseding,
        superseded=closed,
    ),))
    applied = manager.apply_reflection(report, layer="long_term")

    return (
        manager.sources_for("long_term", "run-executive"),
        manager.origin_chain("long_term", "run-executive"),
        applied.counts,
    )


def evaluate_executive_provenance(seed: int = DEFAULT_SEED) -> Dict[str, Any]:
    """The provenance half of the executive slice: ``sources_for`` measured.

    The expected evidence is a literal of the seeded construction -- the
    superseded line first (the retained closed record), then the consolidated
    contribution, then the current record -- and ``source_monitoring_accuracy``
    is the exact fraction of expected lines the measured query reproduces.
    Determinism: a second, independent manager gives the same evidence.
    """
    measured, origin_chain, counts = _run_executive_provenance(seed)
    epoch = _now_epoch()
    tr0 = epoch - 3 * 86400
    tr1 = epoch - 2 * 86400
    tr2 = epoch - 86400
    expected = (
        SourceRecord(
            source="run-executive", action="superseded", at=_iso_of(tr2),
            item_id="run-executive", valid_from=_iso_of(tr1),
        ),
        SourceRecord(
            source="run-executive", action="consolidated", at=_iso_of(tr0),
            item_id="executive-e1", valid_from=_iso_of(tr0),
        ),
        SourceRecord(
            source="run-executive", action="current", at=_iso_of(tr2),
            item_id="run-executive", valid_from=_iso_of(tr2),
        ),
    )
    source_monitoring_accuracy = (
        sum(1 for m, e in zip(measured, expected) if m == e) / len(expected)
        if len(measured) == len(expected)
        else 0.0
    )

    measured_again, chain_again, counts_again = _run_executive_provenance(seed)
    determinism = (
        measured_again == measured
        and chain_again == origin_chain
        and counts_again == counts
    )

    def row(record: SourceRecord) -> Dict[str, Any]:
        return {
            "source": record.source,
            "action": record.action,
            "at": record.at,
            "item_id": record.item_id,
            "valid_from": record.valid_from,
        }

    return {
        "applied": counts,
        "records": [row(record) for record in measured],
        "expected_records": [row(record) for record in expected],
        "origin_chain": list(origin_chain),
        "source_monitoring_accuracy": source_monitoring_accuracy,
        "determinism": determinism,
    }


def evaluate_executive(seed: int = DEFAULT_SEED) -> Dict[str, Any]:
    """The executive slice: the working-memory sequence plus the provenance query."""
    working = evaluate_executive_working(seed)
    provenance = evaluate_executive_provenance(seed)
    return {
        "label": EXECUTIVE_LABEL,
        "disclaimer": EXECUTIVE_DISCLAIMER,
        "method": EXECUTIVE_METHOD,
        "now": NOW_ISO,
        "capacity": EXECUTIVE_WORKING_CAPACITY,
        "metrics": {
            "capacity_respected": working["capacity_respected"],
            "lru_evicted_correctly": working["lru_evicted_correctly"],
            "update_in_place": working["update_in_place"],
            "inhibit_reversible": working["inhibit_reversible"],
            "evicted_not_inhibited": working["evicted_not_inhibited"],
            "source_monitoring_accuracy": provenance["source_monitoring_accuracy"],
            "determinism": working["determinism"] and provenance["determinism"],
        },
        "working": working,
        "provenance": provenance,
    }


def evaluate_calibration(
    scenario: Dict[str, Any], top_k: int, retriever: SmartRetrieval
) -> Dict[str, Any]:
    """The metamemory calibration of the ranking, measured on this scenario.

    Same pool build and same ``smart_search`` call as ``evaluate_retrieval`` --
    nothing re-implemented. Per chain query the confidence comes from
    ``confidence_from_results`` over the ranked rows and the correctness from
    the gold top-1 verdict (the retrieved first row is the query's current
    fact), so the ECE is plain arithmetic over measured pairs -- no claim
    without data, and the reliability bins travel beside the number.

    The ranked rows are enriched read-only with the ``_temporal`` projection of
    their pool rows: ``smart_retrieval``'s contract funnel strips the temporal
    view from every returned row (the result contract never grows a key), but
    the ranking's recency tie-break -- the evidence that decided the tied top
    on this scenario -- read exactly that projection from the pool rows. The
    enrichment copies the projection into a local dict; no returned row and no
    result-contract key is touched. The abstention queries are measured the
    same way: the keyword branch abstains on zero-overlap queries (T30), the
    ranking is empty and the confidence reads the documented abstention floor
    0.0.
    """
    pair_rows: List[Dict[str, Any]] = []
    for query in scenario["queries"]:
        pool = _pool(scenario, query["text"])
        pool_by_id = {row["id"]: row for row in pool}
        ranked = retriever.smart_search(query["text"], keyword_results=pool, top_k=top_k)
        evidence_rows: List[Dict[str, Any]] = []
        for row in ranked:
            enriched = dict(row)
            pool_row = pool_by_id.get(row.get("id"))
            if pool_row is not None:
                temporal = pool_row.get(TEMPORAL_METADATA_PREFIX)
                if temporal is not None:
                    enriched[TEMPORAL_METADATA_PREFIX] = temporal
            evidence_rows.append(enriched)
        confidence = confidence_from_results(evidence_rows)
        correct = (
            1
            if ranked and ranked[0].get("id") == query["relevant_ids"][0]
            else 0
        )
        pair_rows.append(
            {
                "query": query["text"],
                "project": query["project"],
                "confidence": confidence,
                "correct": correct,
            }
        )
    pairs = [(row["confidence"], row["correct"]) for row in pair_rows]
    ece = expected_calibration_error(pairs, n_bins=CALIBRATION_N_BINS)
    accuracy = (
        sum(correct for _, correct in pairs) / len(pairs) if pairs else 0.0
    )
    bins = list(reliability_bins(pairs, n_bins=CALIBRATION_N_BINS))

    abstention_confidences: List[float] = []
    for query in build_abstention_queries(scenario["seed"]):
        pool = _pool(scenario, query["text"])
        ranked = retriever.smart_search(query["text"], keyword_results=pool, top_k=top_k)
        abstention_confidences.append(confidence_from_results(ranked))
    abstention = {
        "queries": len(abstention_confidences),
        "mean_confidence": (
            sum(abstention_confidences) / len(abstention_confidences)
            if abstention_confidences
            else 0.0
        ),
        "max_confidence": max(abstention_confidences, default=0.0),
        "check": (
            "every abstention query reports confidence exactly 0.0: the "
            "keyword branch abstains on zero-overlap queries (T30), the "
            "ranking is empty and confidence_from_results reads the "
            "abstention floor 0.0"
        ),
        "check_passed": all(value == 0.0 for value in abstention_confidences),
    }
    return {
        "label": CALIBRATION_LABEL,
        "n_bins": CALIBRATION_N_BINS,
        "confidence_ece": ece,
        "confidence_accuracy": accuracy,
        "confidence_bins": bins,
        "pairs": pair_rows,
        "abstention_confidence": abstention,
        "method": CALIBRATION_METHOD,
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
    abstention = evaluate_abstention(
        scenario, top_k, retriever, build_abstention_queries(seed)
    )
    slices = compute_ability_slices(conflicts, temporal, rows, abstention, top_k)
    calibration = evaluate_calibration(scenario, top_k, retriever)
    prospective = evaluate_prospective(seed)
    procedural = evaluate_procedural(seed)
    retention = evaluate_retention(seed)
    activation = evaluate_activation(seed)
    schema = evaluate_schema(seed)
    transactive = evaluate_transactive(seed)
    executive = evaluate_executive(seed)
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
        "ability_slices": slices,
        "calibration": calibration,
        "prospective": prospective,
        "procedural": procedural,
        "retention": retention,
        "activation": activation,
        "schema": schema,
        "transactive": transactive,
        "executive": executive,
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