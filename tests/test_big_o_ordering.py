"""Ordering pins for the S5 Big-O wave (odd/tasks/s5-big-o.md, T1, S1+S4).

S1 replaces two full O(N log N) sorts with partial selection
(``heapq.nlargest``/``heapq.nsmallest``) in ``find_related`` and
``_expand_candidate_pool``; S4 precomputes the tag-slug normalization once
per pool instead of re-normalizing per row per check. Both must be
byte-identical to the full-sort / per-row-filter equivalents they replace.

These tests pin that equivalence on seeded corpora: every selection is
compared against a ``sorted()`` reference computed independently of the
implementation, including the tie-breaks (stable corpus order on equal
similarities in ``find_related``; id ascending on equal cosines in
``_expand_candidate_pool``), and the tag filter is compared against the
documented single-row predicate ``_row_carries_query_tags`` applied row by
row.

Stdlib only; every provider is a deterministic fake, no test opens a socket
or touches ``~/.engram``.
"""

import math
import os
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(os.path.join(REPO, "src"))

from providers import Provider  # noqa: E402
from rhizoma_core import (  # noqa: E402
    SmartRetrieval,
    _filter_pool_by_query_tags,
    _row_carries_query_tags,
)
from stores import EmbeddingStore, RerankStore  # noqa: E402


class TableProvider(Provider):
    """Deterministic embed: every text's vector comes from a seeded table.

    Cosine ranking is then a lookup, identical on every machine: a row's
    similarity to the query is whatever the table says it is, and two rows
    sharing a vector share a bit-identical score (the tie fixtures need it).
    """

    def __init__(self, table, default=(1.0, 0.0)):
        self.table = dict(table)
        self.default = list(default)

    def embed(self, texts, *, role="document"):
        return [list(self.table.get(t, self.default)) for t in texts]

    def rerank(self, query, docs):
        return []

    def is_available(self):
        return True

    def name(self):
        return "table-stub"


def make_retrieval(provider):
    """A retriever with in-memory caches: no I/O at all."""
    return SmartRetrieval(
        provider=provider,
        store=EmbeddingStore(cache_path=None),
        rerank_store=RerankStore(cache_path=None),
    )


def _cosine_to_query(vec):
    """The plain cosine of *vec* against the query vector ``[1.0, 0.0]``.

    The reference side of the comparison: an independent formula, not the
    implementation's hoisted one. The fixtures keep the cosines well
    separated, so no float noise can reorder the reference.
    """
    dot = 1.0 * vec[0] + 0.0 * vec[1]
    qn = math.sqrt(1.0 * 1.0 + 0.0 * 0.0)
    dn = math.sqrt(vec[0] * vec[0] + vec[1] * vec[1])
    return dot / (qn * dn)


def _expansion_id_key(row):
    """The documented expansion tie-break, re-implemented for the reference.

    Numeric ids compare numerically (``bool`` excluded), everything else by
    its string form: the same shape ``SmartRetrieval._expansion_id_key``
    documents, written out here so the reference stays independent.
    """
    rid = row.get("id")
    if isinstance(rid, (int, float)) and not isinstance(rid, bool):
        return (0, float(rid), "")
    return (1, 0.0, "" if rid is None else str(rid))


# --------------------------------------------------------------------------
# S1 -- find_related: partial selection equals the full-sort reference.
# --------------------------------------------------------------------------

# t values whose cosines against [1, 0] are well separated:
# 1.0, 0.9701, 0.8, 0.7071, 0.5547, 0.3162 for t = 0, 0.25, 0.75, 1, 1.5, 3.
_DISTINCT_TS = [0.0, 0.75, 1.5, 0.25, 3.0, 1.0]


def test_find_related_matches_the_full_sort_reference():
    corpus = [
        {"id": i, "title": "t%d" % i, "content": "c%d" % i}
        for i in range(1, 7)
    ]
    table = {"c%d" % i: [1.0, t] for i, t in zip(range(1, 7), _DISTINCT_TS)}
    retrieval = make_retrieval(TableProvider(table))

    top_k = 3
    result = retrieval.find_related(
        obs_id=99, content="q", corpus=corpus, top_k=top_k
    )

    # Independent reference: the same rows scored by the plain cosine,
    # full-sorted descending and sliced -- the equivalence S1 must keep.
    rows = [
        {"id": r["id"], "similarity": _cosine_to_query(table[r["content"]])}
        for r in corpus
    ]
    expected = sorted(rows, key=lambda x: x["similarity"], reverse=True)[:top_k]

    assert [r["id"] for r in result] == [r["id"] for r in expected]
    # The returned similarities are the reference's values and descend.
    ref_by_id = {r["id"]: r["similarity"] for r in rows}
    sims = [r["similarity"] for r in result]
    assert sims == sorted(sims, reverse=True)
    for r in result:
        assert abs(r["similarity"] - ref_by_id[r["id"]]) < 1e-12


def test_find_related_keeps_corpus_order_on_equal_similarities():
    # Eight rows sharing one vector: every similarity is bit-identical, so
    # the order is pure stability -- the corpus order, minus the observation.
    corpus = [
        {"id": i, "title": "t%d" % i, "content": "same"}
        for i in range(10, 18)
    ]
    retrieval = make_retrieval(TableProvider({"same": [1.0, 0.0]}))

    result = retrieval.find_related(
        obs_id=13, content="q", corpus=corpus, top_k=3
    )

    rows = [
        {"id": r["id"], "similarity": _cosine_to_query([1.0, 0.0])}
        for r in corpus
        if r["id"] != 13
    ]
    expected = sorted(rows, key=lambda x: x["similarity"], reverse=True)[:3]

    assert [r["id"] for r in result] == [r["id"] for r in expected]
    # The stability pin itself: corpus order, observation excluded.
    assert [r["id"] for r in result] == [10, 11, 12]


# --------------------------------------------------------------------------
# S1 -- _expand_candidate_pool: partial selection equals the full sort.
# --------------------------------------------------------------------------


def test_expand_candidate_pool_matches_the_full_sort_reference():
    # Seeded corpus: distinct cosines plus one tied pair, and a limit below
    # the pool so the selection is partial.
    corpus = [
        {"id": 5, "title": "a", "content": "c5"},
        {"id": 2, "title": "b", "content": "c2"},
        {"id": 9, "title": "c", "content": "c9"},
        {"id": 7, "title": "d", "content": "c7"},
        {"id": 1, "title": "e", "content": "c1"},
    ]
    # c9 and c7 share a vector -> tied cosine -> id ascending tie-break
    # (7 before 9, whatever the corpus order).
    table = {
        "c5": [1.0, 0.0],   # cosine 1.0
        "c2": [1.0, 1.0],   # 0.7071
        "c9": [1.0, 0.5],   # 0.8944 (tied with c7)
        "c7": [1.0, 0.5],   # 0.8944
        "c1": [1.0, 2.0],   # 0.4472
    }
    retrieval = make_retrieval(TableProvider(table))
    limit = 3

    out = retrieval._expand_candidate_pool("q", [], None, corpus, limit, ())
    # keyword_results is empty, so the output is exactly the merged rows.

    rows = [(r, _cosine_to_query(table[r["content"]])) for r in corpus]
    expected = sorted(rows, key=lambda p: (-p[1], _expansion_id_key(p[0])))[:limit]

    assert out == [
        {
            "id": row.get("id"),
            "title": row.get("title", ""),
            "content": row.get("content", ""),
        }
        for row, _ in expected
    ]
    # The merged-row contract: exactly id, title and content.
    for row in out:
        assert set(row) == {"id", "title", "content"}
    # The tie-break pin: the tied pair enters in id-ascending order.
    assert [row["id"] for row in out] == [5, 7, 9]


# --------------------------------------------------------------------------
# S4 -- the tag precompute is byte-identical to the per-row predicate.
# --------------------------------------------------------------------------

TAGGED_ROWS = [
    {"id": 1, "tags": ["Deploy Ops"]},           # slug -> deploy-ops
    {"id": 2, "tags": ["deploy-ops", "other"]},  # carries both
    {"id": 3, "tags": []},                       # untagged: rejected
    {"id": 4},                                   # no tags key: rejected
    {"id": 5, "tags": [None, 3, "deploy-ops"]},  # non-strings skipped
    "not-a-mapping",                             # rejected
    {"id": 7, "tags": ["OTHER"]},                # slug other, not deploy-ops
]


def test_tag_precompute_is_byte_identical():
    for tags in [
        ("deploy-ops",),
        ("deploy-ops", "other"),
        ("other",),
        ("missing",),
    ]:
        reference = [r for r in TAGGED_ROWS if _row_carries_query_tags(r, tags)]
        assert _filter_pool_by_query_tags(TAGGED_ROWS, tags) == reference


def test_tag_precompute_empty_tags_returns_the_pool_unchanged():
    # The call sites guard with ``if query_tags:``; the helper's documented
    # fast path for an empty tag tuple is the pool itself, untouched.
    rows = list(TAGGED_ROWS)
    assert _filter_pool_by_query_tags(rows, ()) == rows


def test_tag_precompute_does_not_mutate_the_pool():
    rows = list(TAGGED_ROWS)
    snapshot = list(rows)
    _filter_pool_by_query_tags(rows, ("deploy-ops",))
    assert rows == snapshot