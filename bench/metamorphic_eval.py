"""Metamorphic relation (MR) suite for the retrieval/memory library.

Why this exists (audit S19/S20, task T24): fixed-fixture benchmarks ask "was
the judged target retrieved?" and stop there. A metamorphic relation asks a
different question -- "transform the input in a way that must not change the
answer; does the answer change?" -- and it catches ranking, scope and budget
defects that a pinned corpus and a pinned query never show. Every check here
is oracle-free in the external sense: the ground truth is a property of the
transformation itself (invariance, monotonicity, supersession, dedup), never a
judged answer key from a corpus.

The six relations:

* MR-1 irrelevant-document invariance: adding documents with no overlap to the
  candidate pool must not demote the top relevant record of a clear-overlap
  query (relevant record keeps rank 1, before and after).
* MR-2 scope-filter monotonicity: widening a scope filter (removing a filter
  field, or adding a permitted identity) yields a superset of result ids;
  adding a filter yields a subset; a filter never leaks an item outside its
  declared eligible set.
* MR-3 token-budget monotonicity (decision: Option A, 2026-12-16): for the
  same ranked results, increasing ``max_tokens`` never decreases
  ``tokens_used`` (measured: 0 violations in 4000 seeded random fixtures).
  The included-set nesting the original wording asked for is NOT a property of
  ``context_builder.build_context``'s documented greedy skip-continue packing
  ("iteration continues so smaller later items may still fit"), so the check
  records the measured counterexample -- costs 16/7: budget 15 -> [C],
  budget 16 -> [A] -- in its detail as a documented boundary of that design,
  and does not fail on it.
* MR-4 corpus-order invariance (distinct scores): shuffling the input
  candidate order leaves the result id order unchanged when the keyword
  scores are distinct (seeded shuffles).
* MR-5 supersession: an in-force-invalidated record never outranks its current
  replacement -- checked through the existing ``contradiction.InvalidationStage``
  (the invalidated record scores 0.0, stays retrievable, sinks below) and
  through the keyword path's recency tie-break (the current fact leads a tie).
* MR-6 duplicate-insertion invariance: inserting an exact duplicate document
  does not demote the original record and preserves the original distinct-id
  order on the retrieval layer, and the context builder collapses the
  duplicate (the included id set is unchanged). The strong "top-k ids
  unchanged" invariant is deliberately NOT claimed: ``dedup`` is an opt-in
  semantic-path-only stage and the keyword path runs no dedup by design (a
  duplicate legitimately occupies a slot and can push a tail item out of a
  tight window), so the weaker defensible invariant is asserted and the
  boundary is documented in the detail.

Determinism. Everything is a function of ``--seed`` (default 42): the
fixtures are fixed, the shuffles come from one ``random.Random(seed)`` stream,
the invalidation sidecar is written to a system temp directory the check
removes, and every instant is pinned. The report carries no clock at all, so
two runs of the same seed produce byte-identical JSON.

Offline by construction: the retrieval path is ``SmartRetrieval`` +
``KeywordProvider`` (the shipped keyword fallback), the scope filter is
``smart_search``'s own, the invalidation stage reads a sidecar file, and the
budget packing is ``context_builder.build_context``. No network, no API key,
no new dependency, stdlib only.

Output: JSON on stdout (or ``--out``) with per-relation ``name``, ``passed``,
``detail``/``counterexample`` and totals. Exit code 0 only when all relations
pass, 1 when any fails (argparse usage errors stay at 2).

Usage:
    env -u NAN_API_KEY python3 bench/metamorphic_eval.py
    env -u NAN_API_KEY python3 bench/metamorphic_eval.py --seed 7
    env -u NAN_API_KEY python3 bench/metamorphic_eval.py --out /tmp/metamorphic_eval.json
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import tempfile
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence

BENCH_DIR = Path(__file__).resolve().parent
REPO_ROOT = BENCH_DIR.parent

# The modules under test live flat in src/; the bench helpers in bench/.
sys.path.insert(0, str(BENCH_DIR))
sys.path.insert(0, str(REPO_ROOT / "src"))

from rhizoma.context.context_builder import build_context  # noqa: E402
from contradiction import (  # noqa: E402
    InvalidationStage,
    decide,
    invalidations_from_decisions,
    save_invalidations,
)
from providers import KeywordProvider  # noqa: E402
from run_benchmark import keyword_score  # noqa: E402
from rhizoma_core import SmartRetrieval  # noqa: E402
from sources import TEMPORAL_METADATA_PREFIX, TemporalFields  # noqa: E402

DEFAULT_SEED = 42

_METHOD = (
    "metamorphic relations over the offline keyword path only: SmartRetrieval "
    "+ KeywordProvider (the shipped fallback), smart_search's own scope filter, "
    "contradiction.InvalidationStage over a temp sidecar, and "
    "context_builder.build_context. No network, no API key, no new dependency, "
    "stdlib only. MR-3 follows decision Option A (2026-12-16): tokens_used "
    "monotonicity is the checked invariant; the included-set counterexample of "
    "the skip-continue design is recorded as a documented boundary, not a "
    "failure."
)

# --- shared helpers ----------------------------------------------------------


def _epoch(iso: str) -> float:
    """The pinned instant an ISO-8601 string denotes (stdlib, no clock read)."""
    return datetime.fromisoformat(iso).timestamp()


def _pool_row(doc: Dict[str, Any], query: str) -> Dict[str, Any]:
    """One candidate row in the shape the production keyword path ranks.

    The scorer is ``run_benchmark``'s ``keyword_score`` -- the same class of
    scorer the shipped keyword fallback uses, reused instead of re-implemented
    -- and the row carries the same ``_temporal`` projection real
    ``EngramSource`` candidates carry, so the recency tie-break reads the same
    view production does.
    """
    view = doc.get("_temporal") or {}
    return {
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


def _pool(docs: Sequence[Dict[str, Any]], query: str) -> List[Dict[str, Any]]:
    return [_pool_row(doc, query) for doc in docs]


def _retriever() -> SmartRetrieval:
    """The offline retriever: explicit keyword provider, never strict."""
    return SmartRetrieval(provider=KeywordProvider(), strict=False)


def _ranked(
    retriever: SmartRetrieval,
    query: str,
    docs: Sequence[Dict[str, Any]],
    top_k: int = 10,
    scope: Optional[Dict[str, Any]] = None,
) -> List[Dict[str, Any]]:
    return retriever.smart_search(
        query, keyword_results=_pool(docs, query), top_k=top_k, scope=scope
    )


def _ids(rows: Sequence[Dict[str, Any]]) -> List[Any]:
    return [row["id"] for row in rows]


def _scored_ids(rows: Sequence[Dict[str, Any]]) -> List[Any]:
    return [(row["id"], row["hybrid_score"]) for row in rows]


def _result(
    name: str,
    title: str,
    passed: bool,
    detail: Dict[str, Any],
    counterexample: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    return {
        "name": name,
        "title": title,
        "passed": bool(passed),
        "detail": detail,
        "counterexample": counterexample,
    }


# --- MR-1: irrelevant-document invariance ------------------------------------


def build_mr1_fixture(seed: int = DEFAULT_SEED) -> Dict[str, Any]:
    """A clear-overlap query, its relevant record, two weaker docs and three
    zero-overlap extras. Same seed, same fixture."""
    return {
        "query": "which database does the atlas project use",
        "relevant_id": 1,
        "base_docs": [
            {
                "id": 1,
                "title": "atlas database",
                "content": "The atlas project uses postgres as its database.",
                "created_at": "2026-01-10T09:00:00+00:00",
            },
            {
                "id": 2,
                "title": "beacon runtime",
                "content": "The beacon project runs on kubernetes clusters.",
                "created_at": "2026-01-11T09:00:00+00:00",
            },
            {
                "id": 3,
                "title": "ops note",
                "content": "The ops channel reported a slow deploy window.",
                "created_at": "2026-01-12T09:00:00+00:00",
            },
        ],
        "extra_docs": [
            {
                "id": 10,
                "title": "facilities",
                "content": "Friday maintenance window for the cooling fans.",
                "created_at": "2026-02-01T09:00:00+00:00",
            },
            {
                "id": 11,
                "title": "catering",
                "content": "The catering menu for the quarterly review.",
                "created_at": "2026-02-02T09:00:00+00:00",
            },
            {
                "id": 12,
                "title": "parking",
                "content": "Parking badges expire at the end of the month.",
                "created_at": "2026-02-03T09:00:00+00:00",
            },
        ],
    }


def check_mr1(fixture: Dict[str, Any]) -> Dict[str, Any]:
    """MR-1: adding irrelevant documents must not demote the top relevant record."""
    retriever = _retriever()
    query = fixture["query"]
    relevant_id = fixture["relevant_id"]

    baseline = _ranked(retriever, query, fixture["base_docs"])
    augmented = _ranked(
        retriever, query, list(fixture["base_docs"]) + list(fixture["extra_docs"])
    )
    base_ids = _ids(baseline)
    aug_ids = _ids(augmented)
    base_rank = base_ids.index(relevant_id) if relevant_id in base_ids else None
    aug_rank = aug_ids.index(relevant_id) if relevant_id in aug_ids else None
    passed = base_rank == 0 and aug_rank == 0

    detail = {
        "query": query,
        "relevant_id": relevant_id,
        "baseline_ids": base_ids,
        "augmented_ids": aug_ids,
        "relevant_rank_before": base_rank,
        "relevant_rank_after": aug_rank,
    }
    counterexample = None
    if not passed:
        counterexample = {
            "violation": (
                "the relevant record lost rank 1 after the irrelevant documents "
                "joined the pool"
            ),
            "baseline_top": base_ids[0] if base_ids else None,
            "augmented_top": aug_ids[0] if aug_ids else None,
            "augmented_scores": _scored_ids(augmented),
        }
    return _result(
        "MR-1", "irrelevant-document invariance", passed, detail, counterexample
    )


# --- MR-2: scope-filter monotonicity ------------------------------------------


def build_mr2_fixture(seed: int = DEFAULT_SEED) -> Dict[str, Any]:
    """Five scoped documents over one query, with the filter pairs and the
    declared eligible id sets the relation is checked against.

    The eligible sets are the fixture's own ground truth: the scopes are
    written here, so which ids a filter must keep is a fact of the fixture,
    never a re-derivation through the production matcher.
    """
    strict = {"project": "atlas", "kind": "project"}
    wide_field = {"project": "atlas"}  # strict widened: the kind field removed
    wide_perm = {"project": "atlas", "include_private": True}  # permitted identity added
    agent = {"agent": "agent-a"}  # the identity a private doc declares
    return {
        "query": "atlas project database",
        "docs": [
            {
                "id": 1,
                "title": "atlas db",
                "content": "The atlas project uses postgres as its database.",
                "created_at": "2026-01-10T09:00:00+00:00",
                "scope": {"project": "atlas", "kind": "project", "visibility": "shared"},
            },
            {
                "id": 6,
                "title": "atlas docs",
                "content": "The atlas project documentation covers the database guide.",
                "created_at": "2026-01-11T09:00:00+00:00",
                "scope": {
                    "project": "atlas",
                    "kind": "documentation",
                    "visibility": "shared",
                },
            },
            {
                "id": 3,
                "title": "atlas secret",
                "content": "The atlas deploy secret key rotation procedure.",
                "created_at": "2026-01-12T09:00:00+00:00",
                "scope": {
                    "project": "atlas",
                    "kind": "project",
                    "visibility": "private",
                    "agent": "agent-a",
                },
            },
            {
                "id": 4,
                "title": "atlas backup",
                "content": "The atlas project backup policy for the database.",
                "created_at": "2026-01-13T09:00:00+00:00",
                "scope": {"project": "atlas", "kind": "project", "visibility": "private"},
            },
            {
                "id": 2,
                "title": "beacon",
                "content": "The beacon project runs on kubernetes clusters.",
                "created_at": "2026-01-14T09:00:00+00:00",
                "scope": {"project": "beacon", "kind": "technical", "visibility": "shared"},
            },
        ],
        "widening_pairs": [(strict, wide_field), (wide_field, wide_perm)],
        "narrowing_pairs": [(wide_field, strict), (wide_perm, wide_field)],
        "eligible": [
            {"scope": strict, "ids": [1]},
            {"scope": wide_field, "ids": [1, 6]},
            {"scope": wide_perm, "ids": [1, 6, 4]},
            {"scope": agent, "ids": [3]},
        ],
    }


def check_mr2(fixture: Dict[str, Any]) -> Dict[str, Any]:
    """MR-2: widening yields a superset, adding a filter yields a subset, and
    a filter never leaks an item outside its declared eligible set."""
    retriever = _retriever()
    query = fixture["query"]
    docs = fixture["docs"]

    def ids_of(scope: Optional[Dict[str, Any]]) -> List[Any]:
        return _ids(_ranked(retriever, query, docs, top_k=10, scope=scope))

    violations: List[Dict[str, Any]] = []
    widening_rows: List[Dict[str, Any]] = []
    for narrow, wide in fixture["widening_pairs"]:
        n_ids, w_ids = ids_of(narrow), ids_of(wide)
        superset = set(n_ids) <= set(w_ids)
        widening_rows.append(
            {"narrow": narrow, "wide": wide, "narrow_ids": n_ids, "wide_ids": w_ids, "superset": superset}
        )
        if not superset:
            violations.append(
                {
                    "kind": "widening_not_superset",
                    "narrow": narrow,
                    "wide": wide,
                    "narrow_ids": n_ids,
                    "wide_ids": w_ids,
                    "missing_from_wide": sorted(set(n_ids) - set(w_ids), key=str),
                }
            )

    narrowing_rows: List[Dict[str, Any]] = []
    for base, narrowed in fixture["narrowing_pairs"]:
        b_ids, n_ids = ids_of(base), ids_of(narrowed)
        subset = set(n_ids) <= set(b_ids)
        narrowing_rows.append(
            {"base": base, "narrowed": narrowed, "base_ids": b_ids, "narrowed_ids": n_ids, "subset": subset}
        )
        if not subset:
            violations.append(
                {
                    "kind": "filter_addition_not_subset",
                    "base": base,
                    "narrowed": narrowed,
                    "base_ids": b_ids,
                    "narrowed_ids": n_ids,
                    "extra_in_narrowed": sorted(set(n_ids) - set(b_ids), key=str),
                }
            )

    eligible_rows: List[Dict[str, Any]] = []
    for entry in fixture["eligible"]:
        got = ids_of(entry["scope"])
        expected = list(entry["ids"])
        leaked = [i for i in got if i not in expected]
        eligible_rows.append(
            {"scope": entry["scope"], "returned_ids": got, "eligible_ids": expected, "leaked_ids": leaked}
        )
        if leaked:
            violations.append(
                {
                    "kind": "idle_item_leak",
                    "scope": entry["scope"],
                    "returned_ids": got,
                    "eligible_ids": expected,
                    "leaked_ids": leaked,
                }
            )

    passed = not violations
    detail = {
        "query": query,
        "widening_pairs": widening_rows,
        "narrowing_pairs": narrowing_rows,
        "eligible_checks": eligible_rows,
    }
    counterexample = {"violations": violations} if violations else None
    return _result(
        "MR-2", "scope-filter monotonicity", passed, detail, counterexample
    )


# --- MR-3: token-budget monotonicity (Option A) -------------------------------

# The measured included-set counterexample of build_context's documented
# greedy skip-continue packing (decision: Option A, 2026-12-16). Section
# costs: A = 16 tokens ("ID: A\n" + 55 chars), C = 7 ("ID: C\n" + 19 chars).
# Budget 15 cannot hold A, so it packs [C]; budget 16 fits A, and C then no
# longer fits the remaining budget -- the smaller budget's included set {C}
# is not a subset of the larger budget's {A}. The check measures this probe at
# runtime and records the result; it never fails on it.
_MR3_BOUNDARY_ITEMS = (
    {"id": "A", "title": "", "content": "x" * 55, "score": 3.0},
    {"id": "C", "title": "", "content": "y" * 19, "score": 1.0},
)

# The seeded random-search instance found during the probe (Random(1234),
# trial 5): section costs per id [(0,4),(1,3),(2,8),(3,6),(4,6),(5,6)],
# budget 33 -> {0,1,3,4,5}, budget 38 -> {0,1,2,3,4}: item 5 is included under
# the smaller budget and absent from the larger one.
_MR3_RANDOM_SEARCH_NOTE = (
    "random-search instance (seed 1234, trial 5): section costs per id "
    "[(0,4),(1,3),(2,8),(3,6),(4,6),(5,6)], budget 33 -> {0,1,3,4,5}, "
    "budget 38 -> {0,1,2,3,4}; item 5 is in the smaller budget's included set "
    "and absent from the larger one"
)


def build_mr3_fixture(seed: int = DEFAULT_SEED) -> Dict[str, Any]:
    """Four ranked results with distinct scores and different section costs,
    and a budget ladder crossing every packing decision."""
    return {
        "results": [
            {"id": 1, "title": "top", "content": "x" * 55, "score": 4.0},
            {"id": 2, "title": "mid", "content": "y" * 39, "score": 3.0},
            {"id": 3, "title": "low", "content": "z" * 19, "score": 2.0},
            {"id": 4, "title": "tail", "content": "w" * 7, "score": 1.0},
        ],
        "budgets": [0, 1, 5, 8, 15, 16, 23, 30, 40, 1000],
    }


def _skip_continue_boundary_probe(build_fn: Callable[..., Any]) -> Dict[str, Any]:
    """Measure the skip-continue counterexample at runtime.

    ``reproduced`` is true when the shipped packer still violates included-set
    nesting on the boundary items; if a future build_context packs nested
    inclusion, the probe says so and the recorded boundary note is stale. The
    probe is informational: it never decides the relation's pass.
    """
    b15 = build_fn(list(_MR3_BOUNDARY_ITEMS), max_tokens=15)
    b16 = build_fn(list(_MR3_BOUNDARY_ITEMS), max_tokens=16)
    ids_15 = [item["id"] for item in b15.items]
    ids_16 = [item["id"] for item in b16.items]
    return {
        "reproduced": ids_15 == ["C"] and ids_16 == ["A"],
        "budget_15": {"included_ids": ids_15, "tokens_used": b15.tokens_used},
        "budget_16": {"included_ids": ids_16, "tokens_used": b16.tokens_used},
        "violation": (
            "the smaller budget's included set is not a subset of the larger "
            "budget's: {C} vs {A}" if ids_15 == ["C"] and ids_16 == ["A"] else None
        ),
        "random_search_instance": _MR3_RANDOM_SEARCH_NOTE,
    }


def check_mr3(
    fixture: Dict[str, Any],
    build_fn: Callable[..., Any] = build_context,
) -> Dict[str, Any]:
    """MR-3 (Option A): increasing ``max_tokens`` never decreases
    ``tokens_used`` for the same ranked results.

    The included-set nesting the original wording asked for is not a property
    of build_context's documented greedy skip-continue packing, so it is
    recorded in the detail as a measured boundary, not checked as an
    invariant. ``build_fn`` is injectable so a deliberately violating
    implementation can be fed to the check and caught.
    """
    budgets = fixture["budgets"]
    results = fixture["results"]
    rows: List[Dict[str, Any]] = []
    violations: List[Dict[str, Any]] = []
    previous: Optional[Dict[str, Any]] = None
    for budget in budgets:
        bundle = build_fn(results, max_tokens=budget)
        row = {
            "max_tokens": budget,
            "tokens_used": bundle.tokens_used,
            "included_ids": [item["id"] for item in bundle.items],
        }
        rows.append(row)
        if previous is not None and row["tokens_used"] < previous["tokens_used"]:
            violations.append(
                {
                    "kind": "tokens_used_decreased",
                    "budget": budget,
                    "tokens_used": row["tokens_used"],
                    "previous_budget": previous["max_tokens"],
                    "previous_tokens_used": previous["tokens_used"],
                }
            )
        previous = row

    boundary = _skip_continue_boundary_probe(build_fn)
    passed = not violations
    detail = {
        "budgets": rows,
        "skip_continue_boundary": boundary,
        "relation_scope": (
            "tokens_used monotonicity only (Option A, 2026-12-16); included-set "
            "nesting is not a property of build_context's skip-continue design"
        ),
    }
    counterexample = {"violations": violations} if violations else None
    return _result(
        "MR-3", "token-budget monotonicity (tokens_used)", passed, detail, counterexample
    )


# --- MR-4: corpus-order invariance (distinct scores) --------------------------


def build_mr4_fixture(seed: int = DEFAULT_SEED) -> Dict[str, Any]:
    """Four documents with strictly decreasing keyword overlap: distinct
    scores, so the order is decided by the scores alone."""
    return {
        "query": "alpha beta gamma delta epsilon zeta",
        "docs": [
            {
                "id": 1,
                "title": "",
                "content": "alpha beta gamma delta epsilon zeta",
                "created_at": "2026-01-01T09:00:00+00:00",
            },
            {
                "id": 2,
                "title": "",
                "content": "alpha beta gamma delta epsilon",
                "created_at": "2026-01-02T09:00:00+00:00",
            },
            {
                "id": 3,
                "title": "",
                "content": "alpha beta gamma delta",
                "created_at": "2026-01-03T09:00:00+00:00",
            },
            {
                "id": 4,
                "title": "",
                "content": "alpha beta gamma",
                "created_at": "2026-01-04T09:00:00+00:00",
            },
        ],
        "shuffles": 5,
        "seed": seed,
    }


def check_mr4(fixture: Dict[str, Any]) -> Dict[str, Any]:
    """MR-4: seeded shuffles of the candidate order leave the result id order
    unchanged when the keyword scores are distinct."""
    retriever = _retriever()
    query = fixture["query"]
    rows = _pool(fixture["docs"], query)
    scores = [row["keyword_score"] for row in rows]
    distinct = len(set(scores)) == len(scores)

    reference = _ids(retriever.smart_search(query, keyword_results=rows, top_k=10))
    rng = random.Random(fixture["seed"])
    orders: Dict[str, List[Any]] = {"reference": reference}
    differing: List[Dict[str, Any]] = []
    for step in range(fixture["shuffles"]):
        shuffled = list(rows)
        rng.shuffle(shuffled)
        got = _ids(retriever.smart_search(query, keyword_results=shuffled, top_k=10))
        orders[f"shuffle_{step}"] = got
        if got != reference:
            differing.append({"shuffle": step, "order": got})

    passed = not differing
    detail = {
        "query": query,
        "scores": scores,
        "scores_distinct": distinct,
        "orders": orders,
    }
    counterexample = (
        {"differing_orders": differing, "reference_order": reference} if differing else None
    )
    return _result(
        "MR-4", "corpus-order invariance (distinct scores)", passed, detail, counterexample
    )


# --- MR-5: supersession --------------------------------------------------------


def build_mr5_fixture(seed: int = DEFAULT_SEED) -> Dict[str, Any]:
    """An obsolete fact and its current replacement over the same subject and
    slot, with the pinned instant 30 days after the replacement took over.

    The pair is the reference shape of the contradiction rules: the later
    memory carries a change marker (``migrated``) over the same subject, so
    ``decide`` reads ``temporal_change`` and the invalidation closes the
    obsolete record's window.
    """
    obsolete_created = "2026-01-10T09:00:00+00:00"
    current_created = "2026-03-10T09:00:00+00:00"
    return {
        "query": "which language does the project atlas use now",
        "obsolete": {
            "id": 1,
            "title": "atlas lang",
            "content": "The project atlas runs on python.",
            "created_at": obsolete_created,
            "_temporal": {"created_at": obsolete_created, "updated_at": obsolete_created},
        },
        "current": {
            "id": 2,
            "title": "atlas lang",
            "content": "The project atlas migrated to typescript.",
            "created_at": current_created,
            "_temporal": {"created_at": current_created, "updated_at": current_created},
        },
        "now": _epoch(current_created) + 30 * 86400,
        # None: derive the entries through the existing contradiction stage.
        # A fixture may override them (a hand-edited sidecar) to feed the check
        # a deliberately wrong supersession direction.
        "entries": None,
    }


def check_mr5(fixture: Dict[str, Any]) -> Dict[str, Any]:
    """MR-5: an in-force-invalidated record never outranks its current
    replacement.

    Two variants, both required to pass: the existing ``InvalidationStage``
    (the invalidated record scores 0.0, stays in the pool, sinks below the
    current fact) and the keyword path's recency tie-break (tied scores, the
    current fact's later instant leads).
    """
    query = fixture["query"]
    now = fixture["now"]
    obsolete = fixture["obsolete"]
    current = fixture["current"]
    docs = [obsolete, current]

    entries = fixture.get("entries")
    if entries is None:
        decision = decide(obsolete, current, now=now)
        entries = invalidations_from_decisions([decision], now=now)

    variants: List[Dict[str, Any]] = []

    # Variant 1: the invalidation stage over a temp sidecar (removed with the
    # directory; the stage never writes outside the path it is given).
    with tempfile.TemporaryDirectory() as tmp:
        path = str(Path(tmp) / "invalidations.json")
        save_invalidations(path, entries)
        stage = InvalidationStage(path=path, clock=lambda: now)
        retriever = SmartRetrieval(
            provider=KeywordProvider(), strict=False, invalidations=stage
        )
        rows = _ranked(retriever, query, docs)
        ids = _ids(rows)
        current_ok = bool(ids) and ids[0] == current["id"]
        obsolete_retrievable = obsolete["id"] in ids
        obsolete_below = (
            obsolete_retrievable
            and ids.index(obsolete["id"]) > ids.index(current["id"])
        )
        variants.append(
            {
                "name": "invalidation_stage",
                "passed": bool(current_ok and obsolete_retrievable and obsolete_below),
                "ids": ids,
                "scores": _scored_ids(rows),
                "current_rank_1": current_ok,
                "obsolete_retrievable": obsolete_retrievable,
                "obsolete_below_current": obsolete_below,
                "entries": entries,
            }
        )

    # Variant 2: the recency tie-break, no stage.
    retriever = _retriever()
    rows = _ranked(retriever, query, docs)
    ids = _ids(rows)
    current_ok = bool(ids) and ids[0] == current["id"]
    variants.append(
        {
            "name": "recency_tie_break",
            "passed": bool(current_ok),
            "ids": ids,
            "scores": _scored_ids(rows),
            "current_rank_1": current_ok,
        }
    )

    passed = all(variant["passed"] for variant in variants)
    detail = {"query": query, "variants": variants}
    counterexample = None
    if not passed:
        counterexample = {
            "failed_variants": [
                {
                    "name": variant["name"],
                    "ids": variant["ids"],
                    "scores": variant["scores"],
                }
                for variant in variants
                if not variant["passed"]
            ],
            "violation": (
                "an in-force-invalidated (or older, on a tie) record outranks "
                "its current replacement"
            ),
        }
    return _result("MR-5", "supersession", passed, detail, counterexample)


# --- MR-6: duplicate-insertion invariance --------------------------------------


def build_mr6_fixture(seed: int = DEFAULT_SEED) -> Dict[str, Any]:
    """The relevant record plus three zero-overlap notes, and an exact
    duplicate of the relevant record (same title, content and created_at, new
    id) inserted into the pool."""
    relevant_created = "2026-01-10T09:00:00+00:00"
    return {
        "query": "which database does the atlas project use",
        "top_k": 5,
        "base_docs": [
            {
                "id": 1,
                "title": "atlas db",
                "content": "The atlas project uses postgres as its database.",
                "created_at": relevant_created,
                # The temporal view the recency tie-break reads, the same
                # projection EngramSource candidates carry: a duplicate whose
                # created_at moves later must be seen by the tie-break, which
                # reads the view and not the bare key.
                "_temporal": {
                    "created_at": relevant_created,
                    "updated_at": relevant_created,
                },
            },
            {
                "id": 10,
                "title": "note a",
                "content": "unrelated note number one about deploy windows",
                "created_at": "2026-02-01T09:00:00+00:00",
            },
            {
                "id": 11,
                "title": "note b",
                "content": "unrelated note number two about runbooks",
                "created_at": "2026-02-02T09:00:00+00:00",
            },
            {
                "id": 12,
                "title": "note c",
                "content": "unrelated note number three about paging",
                "created_at": "2026-02-03T09:00:00+00:00",
            },
        ],
        "duplicate": {
            "id": 99,
            "title": "atlas db",
            "content": "The atlas project uses postgres as its database.",
            "created_at": relevant_created,
            "_temporal": {
                "created_at": relevant_created,
                "updated_at": relevant_created,
            },
        },
    }


def check_mr6(fixture: Dict[str, Any]) -> Dict[str, Any]:
    """MR-6: inserting an exact duplicate does not demote the original and
    preserves the original distinct-id order (retrieval layer), and the
    context builder collapses the duplicate (included id set unchanged).

    The strong "top-k ids unchanged" invariant is deliberately not claimed:
    ``dedup`` is an opt-in semantic-path-only stage and the keyword path runs
    no dedup by design, so a duplicate legitimately occupies a slot and can
    push a tail item out of a tight window. The boundary is stated in the
    detail.
    """
    retriever = _retriever()
    query = fixture["query"]
    top_k = fixture["top_k"]
    base_docs = fixture["base_docs"]
    duplicate = fixture["duplicate"]
    duplicate_id = duplicate["id"]

    baseline = _ranked(retriever, query, base_docs, top_k=top_k)
    augmented = _ranked(retriever, query, list(base_docs) + [duplicate], top_k=top_k)
    base_ids = _ids(baseline)
    aug_ids = _ids(augmented)
    original_order = [i for i in aug_ids if i != duplicate_id]
    retrieval_ok = bool(base_ids) and aug_ids[0] == base_ids[0] and original_order == base_ids

    # The layer where dedup actually exists: build_context collapses exact
    # duplicates (id or normalized content), higher priority wins.
    b_base = build_context(baseline, max_tokens=100000)
    b_aug = build_context(augmented, max_tokens=100000)
    base_included = [item["id"] for item in b_base.items]
    aug_included = [item["id"] for item in b_aug.items]
    dropped_ids = [item["id"] for item in b_aug.dropped]
    context_ok = aug_included == base_included and duplicate_id in dropped_ids

    passed = bool(retrieval_ok and context_ok)
    detail = {
        "query": query,
        "retrieval_subcheck": {
            "passed": bool(retrieval_ok),
            "baseline_ids": base_ids,
            "augmented_ids": aug_ids,
            "original_order_preserved": original_order == base_ids,
        },
        "context_builder_subcheck": {
            "passed": bool(context_ok),
            "baseline_included_ids": base_included,
            "augmented_included_ids": aug_included,
            "augmented_dropped_ids": dropped_ids,
        },
        "boundary": (
            "the keyword path runs no dedup stage by design (dedup is an "
            "opt-in semantic-path-only stage), so the strong 'top-k ids "
            "unchanged' invariant is not claimed here: a duplicate occupies a "
            "slot and can push a tail item out of a tight window. The "
            "defensible invariant is rank-1 stability plus original "
            "distinct-id order on retrieval, and the collapse on the context "
            "builder layer"
        ),
    }
    counterexample = None
    if not passed:
        counterexample = {
            "violation": (
                "inserting the duplicate changed the top result or the "
                "included set"
            ),
            "baseline_top": base_ids[0] if base_ids else None,
            "augmented_top": aug_ids[0] if aug_ids else None,
            "original_order_preserved": original_order == base_ids,
            "included_set_preserved": aug_included == base_included,
        }
    return _result(
        "MR-6", "duplicate-insertion invariance", passed, detail, counterexample
    )


# --- the suite and the CLI -----------------------------------------------------


def run_suite(seed: int = DEFAULT_SEED) -> Dict[str, Any]:
    """Every relation over its fixture; the report the CLI prints."""
    fixtures = {
        "MR-1": build_mr1_fixture(seed),
        "MR-2": build_mr2_fixture(seed),
        "MR-3": build_mr3_fixture(seed),
        "MR-4": build_mr4_fixture(seed),
        "MR-5": build_mr5_fixture(seed),
        "MR-6": build_mr6_fixture(seed),
    }
    results = [
        check_mr1(fixtures["MR-1"]),
        check_mr2(fixtures["MR-2"]),
        check_mr3(fixtures["MR-3"]),
        check_mr4(fixtures["MR-4"]),
        check_mr5(fixtures["MR-5"]),
        check_mr6(fixtures["MR-6"]),
    ]
    passed = sum(1 for relation in results if relation["passed"])
    return {
        "suite": "metamorphic-relations",
        "seed": seed,
        "relations": results,
        "totals": {
            "relations": len(results),
            "passed": passed,
            "failed": len(results) - passed,
            "all_passed": passed == len(results),
        },
        "method": _METHOD,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        metavar="N",
        help=f"deterministic seed for the shuffles (default: {DEFAULT_SEED})",
    )
    parser.add_argument(
        "--out",
        metavar="PATH",
        help="write the JSON report to this path (it is also printed to stdout)",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    report = run_suite(seed=args.seed)
    text = json.dumps(report, indent=2, ensure_ascii=False)
    print(text)
    if args.out:
        Path(args.out).write_text(text + "\n", encoding="utf-8")
    # Exit 0 only when every relation passed; any failure is a non-zero exit.
    return 0 if report["totals"]["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
