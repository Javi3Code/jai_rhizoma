"""Differential pin for the candidate-pool optimization (memory-migration T4, S2).

Spec: ``odd/tasks/memory-migration.md`` T4 (S2 — «Todo lo que nos pueda
optimizar y tenga sentido ontologico»). The shared candidate-build pool
(``candidate_store._ScoredMixin._search_list`` and
``rhizoma_mcp.LocalStoreCandidateStore.search``) enumerated every stored row
per query, materialised a ``Candidate`` per row and fully sorted the scored
pool before slicing ``top_k`` — work the core's indexed fast path then had to
undo. The optimization (T4) defers ``Candidate`` materialisation to the rows
the top-k selection keeps and replaces the full sort with a bounded
selection. The contract it must not move is the ranking itself: the output is
byte-identical, score descending with ties keeping the store's own order.

What is pinned here, through the public interface only:

* the OLD (pre-change) scoring is reimplemented verbatim below —
  ``_old_search_list`` for the mixin adapters and ``_old_local_store_search``
  for the standalone path — and the NEW ``search`` must return exactly the
  same ranked candidates (same ids, same order, same scores, same titles,
  contents, tags and metadata) over a seeded fixture that exercises ties,
  zero-score rows, ``None``/empty texts, case folding, unicode, pools larger
  than ``top_k``, and every degenerate input (empty query, no surviving term,
  ``top_k <= 0``, ``top_k is None``, ``top_k`` above the pool size);
* the pin runs over all three list-backed surfaces — ``InMemoryCandidateStore``
  (insertion-order tie-break), ``CallerCandidateStore`` (raw caller pool) and
  ``LocalStoreCandidateStore`` (a seeded version-1 store, key-order
  tie-break) — because the change touches the shared mixin and the standalone
  search alike.

No timing assertion: a correctness pin is the contract here; a wall-clock
assertion would be flaky and proves nothing about output identity. Stdlib
plus the repo's own modules; the LocalStore fixture lives in ``tmp_path``.
"""

import dataclasses
import os
import sys

import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(REPO, "src")
MCP_DIR = os.path.join(REPO, "tools", "mcp")
for _path in (SRC, MCP_DIR):
    if _path not in sys.path:
        sys.path.insert(0, _path)

import candidate_store  # noqa: E402
import rhizoma_mcp as mcp  # noqa: E402  (importing it puts src/ on sys.path)
from local_store import LocalStore  # noqa: E402


# --------------------------------------------------------------------------
# The OLD behavior, captured verbatim from the pre-change tree.
#
# ``_old_search_list`` is the pre-change ``_ScoredMixin._search_list``: every
# row through ``_as_candidate``, ``keyword_score`` per row, zero-score rows
# dropped, the full pool sorted by ``(-score, position)`` and sliced to
# ``top_k``. ``_old_local_store_search`` is the pre-change
# ``LocalStoreCandidateStore.search`` scoring loop over the whole-store read.
# If the NEW code ever drifts from these, the differential below fails.
# --------------------------------------------------------------------------


def _old_search_list(rows, query, top_k):
    """The pre-change ``_ScoredMixin._search_list``, verbatim."""
    terms = candidate_store.query_terms(query)
    if not terms or top_k is None or top_k <= 0:
        return []
    scored = []
    for position, item in enumerate(rows):
        candidate = candidate_store._as_candidate(item)
        score = candidate_store.keyword_score(
            terms, candidate.title, candidate.content
        )
        if score <= 0.0:
            continue
        scored.append((dataclasses.replace(candidate, score=score), position))
    ordered = sorted(scored, key=lambda pair: (-pair[0].score, pair[1]))
    return [candidate for candidate, _position in ordered][:top_k]


def _old_local_store_search(store, query, top_k):
    """The pre-change ``LocalStoreCandidateStore.search``, verbatim."""
    if top_k is None or top_k <= 0:
        return []
    stored = store.observations()
    terms = candidate_store.query_terms(query)
    if not terms:
        return []
    scored = []
    for position, obs in enumerate(stored):
        score = candidate_store.keyword_score(
            terms, obs.title or "", obs.content or ""
        )
        if score <= 0.0:
            continue
        scored.append(
            (
                candidate_store.Candidate(
                    id=obs.id,
                    title=obs.title,
                    content=obs.content,
                    score=score,
                    tags=mcp._canonical_observation_tags(obs),
                ),
                position,
            )
        )
    ranked = sorted(scored, key=lambda pair: (-pair[0].score, pair[1]))
    return [candidate for candidate, _ in ranked[:top_k]]


# --------------------------------------------------------------------------
# The seeded fixture: ties, zero-score rows, None/empty texts, case folding,
# unicode, and enough matching rows to overflow every ``top_k`` below.
# --------------------------------------------------------------------------


def _fixture_rows():
    rows = [
        # Edge rows: None and empty texts score zero on every query; unicode
        # and case variants must fold exactly the way ``keyword_score`` folds.
        {"id": "edge-none", "title": None, "content": None},
        {"id": "edge-empty", "title": "", "content": ""},
        {"id": "edge-unicode", "title": "Ünïcöde Tïtle",
         "content": "contenïdo ünicöde con pipeline"},
        {"id": "edge-case", "title": "DePlOyMeNt",
         "content": "deplöyMENT case fold pipeline"},
        {"id": "edge-partial", "title": "pipeline",
         "content": "only the title carries the term"},
        {"id": "edge-both", "title": "deployment",
         "content": "deployment in the content too"},
    ]
    # A generated tail: every row matches "deployment" and most match
    # "pipeline"/"config", so the scored pool overflows every top_k and the
    # tie-break (store order) decides the cut — the exact regime the bounded
    # selection must reproduce bit for bit.
    for i in range(120):
        rows.append(
            {
                "id": f"row-{i:03d}",
                "title": f"Deployment pipeline note {i}" if i % 3 else f"Note {i}",
                "content": (
                    f"deployment config gate {i}"
                    if i % 2
                    else f"deployment pipeline release {i}"
                ),
            }
        )
    return rows


FIXTURE_ROWS = _fixture_rows()

# The standalone store refuses empty content, so its fixture is the same pool
# minus the rows ``LocalStore.write`` would reject; the mixin adapters cover
# the None/empty-text rows above.
LOCAL_STORE_ROWS = [
    row for row in FIXTURE_ROWS
    if isinstance(row.get("content"), str) and row["content"].strip()
]

QUERIES = [
    "deployment pipeline config",   # many matches, ties, overflow
    "deployment",                   # every generated row matches
    "config gate release",          # mixed matches
    "ünïcöde",                      # unicode folding
    "note",                         # title-only matches in the tail
    "the a of go",                  # no surviving term -> []
    "",                             # empty query -> []
]

TOP_KS = [1, 2, 3, 7, 25, 1000, 0, -3, None]


def _assert_same_ranked(new, old, label):
    """Byte-identical ranking: same ids, order, scores and every field."""
    assert [c.id for c in new] == [c.id for c in old], label
    assert [c.score for c in new] == [c.score for c in old], label
    assert new == old, label  # full dataclass equality: title/content/tags/metadata


# --------------------------------------------------------------------------
# The mixin adapters: InMemoryCandidateStore and CallerCandidateStore.
# --------------------------------------------------------------------------


def test_inmemory_search_is_identical_to_the_pre_change_ranking():
    """The memory adapter's output does not move over the whole query grid."""
    store = candidate_store.InMemoryCandidateStore(FIXTURE_ROWS)
    rows = store.candidates  # insertion order: the store's own tie-break
    for query in QUERIES:
        for top_k in TOP_KS:
            new = store.search(query, top_k=top_k)
            old = _old_search_list(rows, query, top_k)
            _assert_same_ranked(new, old, f"memory {query!r} top_k={top_k!r}")


def test_caller_search_is_identical_to_the_pre_change_ranking():
    """The caller adapter scores the raw pool to the same ranking."""
    pool = list(FIXTURE_ROWS)
    store = candidate_store.CallerCandidateStore(pool)
    for query in QUERIES:
        for top_k in TOP_KS:
            new = store.search(query, top_k=top_k)
            old = _old_search_list(pool, query, top_k)
            _assert_same_ranked(new, old, f"caller {query!r} top_k={top_k!r}")
    # The caller's pool is never mutated by a search.
    assert pool == FIXTURE_ROWS


def test_degenerate_inputs_answer_empty_on_both_sides():
    """Empty query, no surviving term, top_k <= 0 and None: [] everywhere."""
    store = candidate_store.InMemoryCandidateStore(FIXTURE_ROWS)
    for query in ("", "the a of go", "x y"):
        for top_k in (0, -3, None):
            assert store.search(query, top_k=top_k) == []
            assert _old_search_list(store.candidates, query, top_k) == []
            assert store.last_error is None


# --------------------------------------------------------------------------
# The standalone path: LocalStoreCandidateStore over a seeded version-1 store.
# --------------------------------------------------------------------------


@pytest.fixture
def seeded_store(tmp_path):
    """A seeded standalone LocalStore (key order is the tie-break)."""
    store = LocalStore(str(tmp_path / "pool.db"))
    try:
        store.write(LOCAL_STORE_ROWS)
    finally:
        store.close()
    return str(tmp_path / "pool.db")


def test_local_store_search_is_identical_to_the_pre_change_ranking(seeded_store):
    """The standalone search does not move over the whole query grid."""
    store = LocalStore(seeded_store)
    try:
        candidates = mcp.LocalStoreCandidateStore(store, seeded_store)
        for query in QUERIES:
            for top_k in TOP_KS:
                new = candidates.search(query, top_k=top_k)
                old = _old_local_store_search(store, query, top_k)
                _assert_same_ranked(
                    new, old, f"local_store {query!r} top_k={top_k!r}"
                )
    finally:
        store.close()


def test_local_store_degenerate_inputs_answer_empty(seeded_store):
    """The standalone degenerate contract: [] and a cleared last_error."""
    store = LocalStore(seeded_store)
    try:
        candidates = mcp.LocalStoreCandidateStore(store, seeded_store)
        for query in ("", "the a of go"):
            for top_k in (0, -3, None):
                assert candidates.search(query, top_k=top_k) == []
                assert candidates.last_error is None
    finally:
        store.close()


def test_local_store_tags_survive_the_selection(seeded_store):
    """The additive tags field rides the selected rows unchanged.

    The bounded selection must not drop or reorder the canonical tag slugs the
    standalone row mapping carries (perf-040 S3 follow-up).
    """
    tagged = LocalStore(seeded_store)
    try:
        tagged.write(
            [
                {"id": "tagged-1", "title": "Deployment pipeline",
                 "content": "deployment config", "tags": ["Deploy Ops", "release"]},
                {"id": "tagged-2", "title": "Deployment config",
                 "content": "deployment gate", "tags": ["ops"]},
            ]
        )
    finally:
        tagged.close()
    store = LocalStore(seeded_store)
    try:
        candidates = mcp.LocalStoreCandidateStore(store, seeded_store)
        rows = candidates.search("deployment", top_k=1000)
        by_id = {c.id: c.tags for c in rows}
        assert by_id["tagged-1"] == ("deploy-ops", "release")
        assert by_id["tagged-2"] == ("ops",)
        # And the ranking still equals the pre-change one on the same store.
        _assert_same_ranked(
            rows, _old_local_store_search(store, "deployment", 1000), "tags pin"
        )
    finally:
        store.close()