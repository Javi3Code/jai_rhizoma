"""Defect-seeded regression bank: known retrieval/memory faults, detected by checks.

Why this exists (audit S19/S20/S21, task T28): a benchmark score says how well
the shipped pipeline performs; it does not say whether the regression checks
that guard it would actually catch the faults they claim to guard. This tool
seeds known retrieval/memory faults -- the failure shapes the 2026-12-16 audit
and the T22 obsolete-recovery fix already produced -- and proves each one is
DETECTED: the same invariant check, run through the real shipped library
components, must PASS on the healthy implementation and FAIL on the faulted
one. The reported ``detection_rate`` (s/S) is the honest effectiveness number
of this bank: S seeded faults, s detected.

The method is the classic seeded-defect method (Boehm/Port): inject a known
fault, confirm the check fails on it, confirm it passes on the healthy code.
Two honest caveats travel with the number:

* a high detection rate on self-seeded faults proves the checks fire on THESE
  faults, not that they cover the fault space -- mutation testing (the AST
  mutants in ``bench/mutation_check.py``) is the complementary instrument, and
  the two must not be confused;
* a fault injected by rewriting a component is only as faithful as the
  rewrite: every fault below is a minimal, named deviation of one real
  shipped behaviour (a tie-break disabled, a matcher blinded, a ledger
  wiped), injected through the public seam of that behaviour -- a module
  attribute patched inside ``try/finally``, or a faulty callable handed to the
  same check -- and never a rewrite of the component under test.

What is evaluated, all through the existing components -- nothing
re-implemented:

* retrieval ordering and the recency tie-break: ``SmartRetrieval`` +
  ``KeywordProvider`` (the offline keyword path) over pool rows carrying the
  same ``_temporal`` projection real ``EngramSource`` candidates carry;
* scope filtering, the private rule and expiry: ``candidate_store.scope_matches``
  at a pinned instant, through ``smart_search``'s own filter seam;
* the bi-temporal invalidation stage on the keyword path: the opt-in
  ``invalidations`` seam of ``SmartRetrieval`` with a stage object;
* the token budget and content dedup: ``context_builder.build_context``;
* reflection provenance and idempotency: ``memory_reflection.reflect`` and
  ``MemoryManager.consolidate`` with in-memory adapters;
* supersession retention: ``MemoryManager.apply_reflection`` + ``history``.

Determinism. The bank is a pure function of the code: every instant is pinned,
every scenario is a fixed literal, no clock is read, no seed is drawn, and no
state is written anywhere -- every component it drives is in-memory (the
keyword retrieval path, the stdlib context builder, the working/episodic
adapters). A second run reproduces the report byte for byte apart from the
generation stamp.

Output: JSON on stdout -- ``seeded``, ``detected``, ``undetected``,
``detection_rate`` and the per-fault harvest (``name``, ``fault``,
``invariant``, ``healthy_check_passed``, ``healthy_error``,
``fault_check_failed``, ``fault_error``, ``detected``). The CLI exits 0 only
when every seeded fault is detected; an undetected fault exits 1, because a
bank that claims to detect everything while missing one is worse than no bank.

Usage:
    env -u NAN_API_KEY python3 bench/defect_bank.py
"""

from __future__ import annotations

import json
import sys
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

BENCH_DIR = Path(__file__).resolve().parent
REPO_ROOT = BENCH_DIR.parent

# The module under test lives flat in src/; the bench helpers live in bench/.
sys.path.insert(0, str(BENCH_DIR))
sys.path.insert(0, str(REPO_ROOT / "src"))

import candidate_store  # noqa: E402
import rhizoma.context.context_builder as context_builder  # noqa: E402
import rhizoma.memory.memory_reflection as memory_reflection  # noqa: E402
import rhizoma.core.rhizoma_core as rhizoma_core  # noqa: E402
from memory_manager import MemoryManager  # noqa: E402
from memory_stack import (  # noqa: E402
    EpisodicMemoryAdapter,
    Observation,
    WorkingMemoryAdapter,
)
from providers import KeywordProvider  # noqa: E402
from rhizoma_core import SmartRetrieval  # noqa: E402
from sources import TEMPORAL_METADATA_PREFIX, TemporalFields  # noqa: E402

# The pinned instant every temporal check reads: "now" is a fact of the
# scenario, not a race against the wall clock.
PINNED_NOW_ISO = "2026-07-15T00:00:00+00:00"
PINNED_NOW = datetime.fromisoformat(PINNED_NOW_ISO).timestamp()

_LABEL = (
    "defect-seeded regression bank: seeded retrieval/memory faults detected "
    "by the same invariant check on the healthy and the faulted implementation"
)
_METHOD = (
    "seeded-defect method (Boehm/Port): each entry injects one named, minimal "
    "deviation of a real shipped behaviour -- a module attribute patched "
    "inside try/finally, or a faulty callable handed to the same check -- and "
    "proves the check passes on the healthy component and fails on the "
    "faulted one. Components: SmartRetrieval + KeywordProvider (offline "
    "keyword path), candidate_store.scope_matches, "
    "context_builder.build_context, memory_reflection.reflect, "
    "MemoryManager.consolidate/apply_reflection with in-memory adapters. "
    "Offline, no API key, stdlib only, nothing written anywhere. The "
    "detection rate proves the checks fire on THESE faults, not that they "
    "cover the fault space (see bench/mutation_check.py for the complementary "
    "mutation instrument)."
)


@dataclass(frozen=True)
class DefectEntry:
    """One seeded fault and the check that must detect it.

    ``check`` runs the invariant with ``inject_fault`` false (the healthy
    implementation) or true (the fault injected). It raises ``AssertionError``
    when the invariant is violated. The bank detects the fault exactly when
    the healthy run passes and the faulted run raises.
    """

    name: str
    fault: str
    invariant: str
    check: Callable[[bool], None]


# --- shared fixtures ---------------------------------------------------------------


def _row(row_id: int, content: str, *, keyword_score: float, created_at: str) -> Dict[str, Any]:
    """One keyword pool row, carrying the same ``_temporal`` projection real
    ``EngramSource`` candidates carry, so the tie-break reads the view the
    production keyword path reads."""
    return {
        "id": row_id,
        "title": "",
        "content": content,
        "keyword_score": keyword_score,
        "scope": {},
        TEMPORAL_METADATA_PREFIX: TemporalFields(created_at=created_at, updated_at=None),
    }


def _tied_pool() -> List[Dict[str, Any]]:
    """Two rows with identical keyword scores, differing only in recency: the
    obsolete fact (id 1, January) and the current one (id 2, June)."""
    return [
        _row(1, "The project atlas runs on python.", keyword_score=2.0, created_at="2026-01-06T09:00:00+00:00"),
        _row(2, "The project atlas runs on python.", keyword_score=2.0, created_at="2026-06-30T09:00:00+00:00"),
    ]


# --- fault 1: the recency tie-break disabled -----------------------------------------


def _check_recency_tiebreak(inject_fault: bool) -> None:
    """On tied keyword scores the current fact must lead the obsolete one.

    The measured failure (T22) was a superseded fact beating its current
    replacement on a tie because stable arrival order won; the fix reads the
    row's recency instant. The fault disables that read entirely: every row
    sorts as undated and arrival order decides again.
    """
    original = rhizoma_core._row_instant
    if inject_fault:
        rhizoma_core._row_instant = lambda item: None  # fault: recency never read
    try:
        retriever = SmartRetrieval(provider=KeywordProvider(), strict=False)
        ranked = retriever.smart_search(
            "Which language does the project atlas use now?", _tied_pool(), top_k=2
        )
        assert ranked[0]["id"] == 2, "the current fact must lead the tied obsolete one"
    finally:
        rhizoma_core._row_instant = original


# --- fault 2: the scope filter ignored, leaking another project ----------------------


def _scope_pool() -> List[Dict[str, Any]]:
    rows = [
        _row(1, "The atlas service runs on python.", keyword_score=3.0, created_at="2026-01-06T09:00:00+00:00"),
        _row(2, "The atlas service deploys on Fridays.", keyword_score=2.0, created_at="2026-02-10T09:00:00+00:00"),
        _row(3, "The beacon service runs on python.", keyword_score=3.0, created_at="2026-01-07T09:00:00+00:00"),
    ]
    rows[0]["scope"] = {"project": "atlas"}
    rows[1]["scope"] = {"project": "atlas"}
    rows[2]["scope"] = {"project": "beacon"}
    return rows


def _check_scope_filter(inject_fault: bool) -> None:
    """A project scope keeps only that project: another project's rows must
    never reach the ranking, on any branch."""
    original = rhizoma_core.scope_matches
    if inject_fault:
        # fault: the scope matcher always passes -- every row leaks
        rhizoma_core.scope_matches = lambda item, scope_filter=None, **kw: True
    try:
        retriever = SmartRetrieval(provider=KeywordProvider(), strict=False)
        ranked = retriever.smart_search(
            "Which service runs on python?",
            _scope_pool(),
            top_k=5,
            scope={"project": "atlas"},
        )
        returned = {row["id"] for row in ranked}
        assert returned == {1, 2}, f"only atlas rows may be returned; got {sorted(returned)}"
    finally:
        rhizoma_core.scope_matches = original


# --- fault 3: the private visibility rule passes -------------------------------------

_PRIVATE_ITEM: Dict[str, Any] = {
    "id": 9,
    "title": "",
    "content": "The atlas private deploy key lives here.",
    "scope": {"project": "atlas", "visibility": "private", "user": "alice"},
}


def _fault_private_rule(item: Mapping[str, Any], scope_filter: Optional[Mapping[str, Any]] = None, *, now: Optional[float] = None) -> bool:
    """fault: the private rule passes -- the item's visibility is rewritten so
    the rule never fires, and everything else matches exactly."""
    faulty_item = dict(item)
    scope = dict(item.get("scope") or {})
    scope["visibility"] = "shared"
    faulty_item["scope"] = scope
    return candidate_store.scope_matches(faulty_item, scope_filter, now=now)


def _check_private_visibility(inject_fault: bool) -> None:
    """A private item matches only a filter carrying its declared identity: a
    project-only filter without it must not pass the item."""
    matcher = _fault_private_rule if inject_fault else candidate_store.scope_matches
    assert matcher(_PRIVATE_ITEM, {"project": "atlas"}, now=PINNED_NOW) is False, (
        "a private item must not pass a filter without its declared identity"
    )


# --- fault 4: expiry ignored, an expired record returned ------------------------------

_EXPIRED_ITEM: Dict[str, Any] = {
    "id": 10,
    "title": "",
    "content": "The atlas launch window note.",
    "scope": {"project": "atlas", "expires_at": "2026-06-01T00:00:00+00:00"},
}


def _fault_expiry_ignored(item: Mapping[str, Any], scope_filter: Optional[Mapping[str, Any]] = None, *, now: Optional[float] = None) -> bool:
    """fault: expiry ignored -- the filter is forced to include expired items."""
    forced = dict(scope_filter or {})
    forced["include_expired"] = True
    return candidate_store.scope_matches(item, forced, now=now)


def _check_expiry(inject_fault: bool) -> None:
    """An item whose window closed before *now* is excluded unless the filter
    explicitly says otherwise."""
    matcher = _fault_expiry_ignored if inject_fault else candidate_store.scope_matches
    assert matcher(_EXPIRED_ITEM, {"project": "atlas"}, now=PINNED_NOW) is False, (
        "an expired item must not be returned"
    )


# --- fault 5: the token budget overflowed ----------------------------------------------

def _pad(text: str, width: int = 43) -> str:
    """Deterministic padding to a fixed width, so the budget arithmetic is exact."""
    return text + " " * max(0, width - len(text))


_BUDGET_RESULTS: List[Dict[str, Any]] = [
    {"id": 1, "content": _pad("alpha service note for the atlas deployment")},
    {"id": 2, "content": _pad("beacon service note for the atlas deployment")},
    {"id": 3, "content": _pad("cobalt service note for the atlas deployment")},
]
_BUDGET_TOKENS = 13  # one 49-char section fits; two do not


def _fault_budget_ignoring(results: Any, *, max_tokens: int, token_counter: Optional[Callable[[str], int]] = None, include_ids: bool = True) -> context_builder.ContextBundle:
    """fault: build_context ignores max_tokens and packs every section."""
    items = list(results)
    sections = [context_builder._render_section(item, include_ids) for item in items]
    return context_builder.ContextBundle(
        text="\n\n".join(sections),
        items=items,
        dropped=[],
        tokens_used=sum(context_builder.estimate_tokens(section) for section in sections),
        max_tokens=max_tokens,
    )


def _check_token_budget(inject_fault: bool) -> None:
    """The bundle never exceeds its budget, and with a budget that fits only
    one section the rest is dropped, not truncated into the context."""
    builder = _fault_budget_ignoring if inject_fault else context_builder.build_context
    bundle = builder(_BUDGET_RESULTS, max_tokens=_BUDGET_TOKENS)
    assert bundle.tokens_used <= _BUDGET_TOKENS, (
        f"token budget overflowed: {bundle.tokens_used} > {_BUDGET_TOKENS}"
    )
    assert len(bundle.items) == 1 and len(bundle.dropped) == 2, (
        "exactly one section fits the budget; the rest must be dropped"
    )


# --- fault 6: dedup missing, duplicate sections included --------------------------------

_DUP_RESULTS: List[Dict[str, Any]] = [
    {"id": 1, "content": "The atlas service runs on python."},
    {"id": 2, "content": "The atlas service runs on python."},  # same content, different id
]


def _check_content_dedup(inject_fault: bool) -> None:
    """Duplicate normalized content is emitted once even under different ids:
    the higher-priority occurrence wins, the later duplicate is dropped."""
    original = context_builder._normalized_content
    if inject_fault:
        # fault: content dedup never fires -- the normalized form is always blank
        context_builder._normalized_content = lambda text: ""
    try:
        bundle = context_builder.build_context(_DUP_RESULTS, max_tokens=1000)
        assert len(bundle.items) == 1, "a duplicate section must not occupy two slots"
        assert len(bundle.dropped) == 1, "the later duplicate must be dropped"
    finally:
        context_builder._normalized_content = original


# --- fault 7: the invalidation stage ignored on the keyword path ------------------------


class _ZeroingInvalidationStage:
    """The healthy stage: the invalidated record's factor is 0.0."""

    def factors(self, items: Sequence[Mapping[str, Any]], *, now: Optional[float] = None) -> List[float]:
        return [0.0 if item.get("id") == 1 else 1.0 for item in items]


class _BlindInvalidationStage:
    """fault: reads the invalidations but ignores them -- every factor 1.0."""

    def factors(self, items: Sequence[Mapping[str, Any]], *, now: Optional[float] = None) -> List[float]:
        return [1.0 for _ in items]


_INVALIDATION_POOL: List[Dict[str, Any]] = [
    # id 1 is invalidated AND newer: without the stage's zeroing it would win
    # the tie, which is exactly what the T22 fix prevents on this path too.
    _row(1, "The atlas note that was invalidated.", keyword_score=2.0, created_at="2026-06-30T09:00:00+00:00"),
    _row(2, "The atlas current note.", keyword_score=2.0, created_at="2026-01-06T09:00:00+00:00"),
]


def _check_keyword_invalidation(inject_fault: bool) -> None:
    """An explicitly invalidated record scores 0.0 on the keyword path and
    sinks below its current replacement (T22's keyword-branch rule)."""
    stage = _BlindInvalidationStage() if inject_fault else _ZeroingInvalidationStage()
    retriever = SmartRetrieval(provider=KeywordProvider(), strict=False, invalidations=stage)
    ranked = retriever.smart_search("atlas notes", _INVALIDATION_POOL, top_k=2)
    by_id = {row["id"]: row for row in ranked}
    assert by_id[1]["hybrid_score"] == 0.0, (
        "an invalidated record must score 0.0 on the keyword path"
    )
    assert ranked[0]["id"] == 2, "the current record must lead the invalidated one"


# --- fault 8: provenance dropped by the reflection pass ---------------------------------

_PROVENANCE_EPISODE: Dict[str, Any] = {
    "id": "ep-1",
    "observations": [{"key": "lang", "value": "python"}],
}


def _check_reflection_provenance(inject_fault: bool) -> None:
    """Every derived record carries the originating episode id, stamped by the
    pass when the candidate carries none (S14 provenance)."""
    original = memory_reflection._episode_id
    if inject_fault:
        # fault: the episode's identity is never read -- nothing gets stamped
        memory_reflection._episode_id = lambda episode: None
    try:
        report = memory_reflection.reflect([_PROVENANCE_EPISODE], [], now=PINNED_NOW)
        assert report.counts["promoted"] == 1, "the scenario must promote exactly one record"
        record = report.promoted[0].record
        assert record.episode_ids == ("ep-1",), (
            "the derived record must carry the originating episode id"
        )
    finally:
        memory_reflection._episode_id = original


# --- fault 9: consolidation idempotency broken, episodes re-applied ---------------------

_CONSOLIDATION_EPISODE = Observation(
    id="ep-1",
    title="chat-1",
    content="The atlas service runs on python.",
    source="chat-1",
    valid_from="2026-01-06T09:00:00+00:00",
)
_CONSOLIDATION_TEXT = "The atlas service runs on python."


def _check_consolidation_idempotency(inject_fault: bool) -> None:
    """Consolidating the same episodes twice never duplicates records: the
    second pass skips the key as already-consolidated and the record content
    carries each episode exactly once."""
    manager = MemoryManager(
        adapters={
            "episodic": EpisodicMemoryAdapter(clock=lambda: PINNED_NOW),
            "long_term": WorkingMemoryAdapter(),
        },
        clock=lambda: PINNED_NOW,
    )
    manager.save("episodic", [_CONSOLIDATION_EPISODE])
    first = manager.consolidate(["chat-1"])
    assert first.promoted == ("chat-1",), "the scenario must promote the key once"
    provenance_backup = None
    if inject_fault:
        # fault: the consolidation ledger forgets what it already consolidated
        provenance_backup = manager._provenance
        manager._provenance = {}
    try:
        second = manager.consolidate(["chat-1"])
    finally:
        if provenance_backup is not None:
            manager._provenance = provenance_backup
    assert second.promoted == () and second.merged == (), (
        "a second consolidation must never re-apply the episodes"
    )
    assert any(
        entry.key == "chat-1" and entry.reason == "already-consolidated"
        for entry in second.skipped
    ), "the second consolidation must skip the key as already-consolidated"
    record = manager.read("long_term", "chat-1")[0]
    assert record.content.count(_CONSOLIDATION_TEXT) == 1, (
        "episodes must not be merged twice into the record content"
    )


# --- fault 10: supersession physically deletes the old record ---------------------------

_SUPERSESSION_EPISODES: List[Dict[str, Any]] = [
    {
        "id": "ep-a",
        "observations": [
            {
                "key": "lang",
                "value": "python",
                "content": "The project atlas runs on python.",
                "timestamp": "2026-01-06T09:00:00+00:00",
            }
        ],
    },
    {
        "id": "ep-b",
        "observations": [
            {
                "key": "lang",
                "value": "typescript",
                "content": "The project atlas migrated to typescript.",
                "timestamp": "2026-06-30T09:00:00+00:00",
            }
        ],
    },
]
_SUPERSESSION_NEW_TEXT = "The project atlas migrated to typescript."


def _check_supersession_retention(inject_fault: bool) -> None:
    """A supersession retains the closed old record -- deprecated, named as
    superseded_by, stamped invalid_at -- so consultation of the original
    records always remains possible (S12/S15). Nothing is physically deleted."""
    report = memory_reflection.reflect(_SUPERSESSION_EPISODES, [], now=PINNED_NOW)
    assert report.counts["superseded"] == 1, "the scenario must supersede exactly once"
    manager = MemoryManager(
        adapters={"long_term": WorkingMemoryAdapter()}, clock=lambda: PINNED_NOW
    )
    original = MemoryManager.apply_reflection
    if inject_fault:
        def _faulty_apply(self: MemoryManager, rep: Any, *, layer: str = "long_term") -> Any:
            applied = original(self, rep, layer=layer)
            # fault: supersession physically deletes the old record -- the
            # retained history of every superseded key is wiped.
            layer_key = self._require_layer(layer)
            for key in applied.superseded:
                self._history[layer_key][key] = []
            return applied

        MemoryManager.apply_reflection = _faulty_apply
    try:
        manager.apply_reflection(report)
        history = manager.history("long_term", "lang")
        assert len(history) == 1, "the superseded record must be retained, never deleted"
        closed = history[0]
        assert closed.deprecated is True, "the retained record must be deprecated"
        assert closed.superseded_by == "lang", "the retained record must name its successor"
        assert closed.invalid_at is not None, "the retained record must carry its window close"
        current = manager.read("long_term", "lang")[0]
        assert current.content == _SUPERSESSION_NEW_TEXT, (
            "the new current record must be served for the key"
        )
    finally:
        MemoryManager.apply_reflection = original


# --- the bank, the evaluation and the CLI ------------------------------------------------

DEFECT_BANK: Tuple[DefectEntry, ...] = (
    DefectEntry(
        name="stale-fact-wins-tied-keyword-score",
        fault="the keyword tie-break recency read is disabled (rhizoma_core._row_instant -> None)",
        invariant="on tied keyword scores the current fact leads the obsolete one",
        check=_check_recency_tiebreak,
    ),
    DefectEntry(
        name="scope-filter-leaks-other-project",
        fault="the scope matcher always passes (rhizoma_core.scope_matches -> True)",
        invariant="a project scope returns only that project's rows",
        check=_check_scope_filter,
    ),
    DefectEntry(
        name="private-visibility-leak",
        fault="the private visibility rule passes (item visibility rewritten to shared)",
        invariant="a private item never passes a filter without its declared identity",
        check=_check_private_visibility,
    ),
    DefectEntry(
        name="expired-record-returned",
        fault="expiry ignored (the filter is forced to include expired items)",
        invariant="an item whose window closed is excluded unless the filter says otherwise",
        check=_check_expiry,
    ),
    DefectEntry(
        name="token-budget-overflow",
        fault="build_context ignores max_tokens and packs every section",
        invariant="the bundle never exceeds its token budget; over-budget items are dropped",
        check=_check_token_budget,
    ),
    DefectEntry(
        name="duplicate-sections-included",
        fault="content dedup never fires (context_builder._normalized_content -> blank)",
        invariant="duplicate normalized content is emitted once even under different ids",
        check=_check_content_dedup,
    ),
    DefectEntry(
        name="invalidation-stage-ignored-on-keyword-path",
        fault="the invalidation stage reads but ignores (every factor 1.0)",
        invariant="an invalidated record scores 0.0 on the keyword path and sinks",
        check=_check_keyword_invalidation,
    ),
    DefectEntry(
        name="reflection-provenance-dropped",
        fault="the episode identity is never read (memory_reflection._episode_id -> None)",
        invariant="every derived record carries the originating episode id",
        check=_check_reflection_provenance,
    ),
    DefectEntry(
        name="consolidation-reapplies-episodes",
        fault="the consolidation ledger forgets what it already consolidated",
        invariant="consolidating the same episodes twice never duplicates records",
        check=_check_consolidation_idempotency,
    ),
    DefectEntry(
        name="supersession-deletes-old-record",
        fault="supersession physically deletes the old record (retained history wiped)",
        invariant="a superseded record is retained -- deprecated, named, stamped -- never deleted",
        check=_check_supersession_retention,
    ),
)


def evaluate_defect(entry: DefectEntry) -> Dict[str, Any]:
    """One entry's harvest: the same check on the healthy and the faulted code."""
    healthy_passed = True
    healthy_error: Optional[str] = None
    try:
        entry.check(False)
    except Exception as exc:
        healthy_passed = False
        healthy_error = f"{type(exc).__name__}: {exc}"

    fault_failed = False
    fault_error: Optional[str] = None
    try:
        entry.check(True)
    except Exception as exc:
        fault_failed = True
        fault_error = f"{type(exc).__name__}: {exc}"

    return {
        "name": entry.name,
        "fault": entry.fault,
        "invariant": entry.invariant,
        "healthy_check_passed": healthy_passed,
        "healthy_error": healthy_error,
        "fault_check_failed": fault_failed,
        "fault_error": fault_error,
        "detected": healthy_passed and fault_failed,
    }


def run_bank() -> Dict[str, Any]:
    """The full evaluation: every seeded fault, healthy and faulted, and the rate."""
    rows = [evaluate_defect(entry) for entry in DEFECT_BANK]
    seeded = len(rows)
    detected = sum(1 for row in rows if row["detected"])
    return {
        "bank": "defect-seeded-regression-bank",
        "label": _LABEL,
        "method": _METHOD,
        "seeded": seeded,
        "detected": detected,
        "undetected": seeded - detected,
        "detection_rate": (detected / seeded) if seeded else 0.0,
        "defects": rows,
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    report = run_bank()
    print(json.dumps(report, indent=2, ensure_ascii=False))
    if report["seeded"] > 0 and report["detected"] == report["seeded"]:
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())