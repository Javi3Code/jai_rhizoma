"""P3b integration: the opt-in ``KeywordIndex`` path in the keyword branch.

The contract this suite pins, one line per group:

* with ``keyword_index=True`` the keyword branch may score/rank through
  ``src/keyword_index.py`` instead of the exhaustive per-row loop, and the
  output is **byte-identical** to the default path -- same ids, same order,
  same score values, same contract keys, same abstention, same scope
  filtering, same invalidation stage, same recency tie-break, for every
  input the differential cases below cover (seeded corpora, every ``top_k``
  shape, scope, invalidation, recency ties, dedup, abstention, empty and
  zero-overlap pools);
* the indexed path declines -- and runs the untouched default path -- for any
  input it cannot verify as exact-index-shaped (scores outside the overlap
  contract, non-numeric scores, malformed rows, factors outside {0.0, 1.0},
  fewer positive candidates than slots), so parity never depends on the fast
  path being applicable;
* the pool index is cached on the retriever, keyed by the pool's posting
  content (id/title/content), and reused across searches over the same pool;
* default OFF: with the flag absent or ``False`` the output is exactly what it
  was before the feature existed (the PRESERVE case pins a hand-computed
  expected list, and the pre-existing keyword-path suites --
  ``test_smart_retrieval.py``, ``test_obsolete_ranking.py``,
  ``test_scoped_retrieval.py`` -- are unchanged and keep passing).

No existing test was changed to make this suite pass; the only edits outside
this file are the two opt-in hygiene pins in ``tests/test_keyword_index.py``,
which the feature itself retires (the index is now referenced by its sanctioned
host, ``rhizoma_core.py``, lazily). Nothing here reads ``~/.engram`` and no
test touches the network.
"""

import copy
import os
import random
import sys

import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "src"))
sys.path.insert(0, os.path.join(REPO, "bench"))

from rhizoma import ContextRetrieval  # noqa: E402
from providers import KeywordProvider  # noqa: E402
from run_benchmark import build_candidates  # noqa: E402
from rhizoma_core import SmartRetrieval  # noqa: E402
from sources import TEMPORAL_METADATA_PREFIX, TemporalFields  # noqa: E402
from stores import EmbeddingStore  # noqa: E402

VOCAB = (
    "token", "bucket", "rate", "limit", "memory", "vector", "index", "query",
    "rerank", "fusion", "embedding", "provider", "cache", "store", "graph",
)


def _seeded_corpus(size: int, seed: int) -> list[dict]:
    """The dense synthetic corpus shape the keyword bench measures at."""
    rng = random.Random(seed)
    docs = []
    for doc_id in range(1, size + 1):
        words = [rng.choice(VOCAB) for _ in range(rng.randint(3, 25))]
        docs.append(
            {"id": doc_id, "title": f"note {doc_id}", "content": " ".join(words)}
        )
    return docs


def _seeded_queries(count: int, seed: int) -> list[str]:
    rng = random.Random(seed)
    return [
        " ".join(rng.choice(VOCAB) for _ in range(rng.randint(1, 4)))
        for _ in range(count)
    ]


def _rows(corpus: list[dict], query: str) -> list[dict]:
    """The bench candidate pool: every doc scored with the exact overlap scorer.

    ``build_candidates`` is the shipped candidate build, so every row's
    ``keyword_score`` is the exact overlap coefficient the index reproduces --
    the pool shape the indexed fast path verifies and accepts.
    """
    return build_candidates(corpus, query)


def _retriever(**kwargs) -> SmartRetrieval:
    """The offline keyword path, exactly as the bench builds it."""
    return SmartRetrieval(
        provider=KeywordProvider(),
        store=EmbeddingStore(cache_path=None),
        **kwargs,
    )


def _both_paths(query: str, pool: list[dict], retriever_kwargs=None,
                call_kwargs=None) -> tuple[list, list]:
    """Run the same search through the default and the indexed retriever.

    Returns ``(default_results, indexed_results)`` asserted byte-equal: same
    list, same dict key sets, same values, same order.
    """
    off = _retriever(**(retriever_kwargs or {}))
    on = _retriever(keyword_index=True, **(retriever_kwargs or {}))
    call = call_kwargs or {}
    default_results = off.smart_search(
        query, keyword_results=copy.deepcopy(pool), **call
    )
    indexed_results = on.smart_search(
        query, keyword_results=copy.deepcopy(pool), **call
    )
    assert default_results == indexed_results
    return default_results, indexed_results


def by_id_value(results, wanted, key):
    return next(r for r in results if r["id"] == wanted)[key]


# --- 1. the differential parity itself ----------------------------------------


def test_indexed_path_is_byte_identical_over_seeded_corpus():
    """Seeded corpora x queries x every top_k shape: full list equality.

    The sanity guard at the end keeps the suite from passing vacuously: at
    least one case must return a non-empty ranking, so the indexed path
    demonstrably ran a ranking rather than an empty pool everywhere.
    """
    corpus = _seeded_corpus(300, 42)
    queries = _seeded_queries(20, 7)
    saw_non_empty = False
    for query in queries:
        pool = _rows(corpus, query)
        for top_k in (1, 5, 10, None, 300, 500):
            default_results, _ = _both_paths(
                query, pool, call_kwargs={"top_k": top_k}
            )
            if default_results:
                saw_non_empty = True
    assert saw_non_empty, "no case ranked anything; the parity is vacuous"


def test_indexed_path_matches_under_scope_filter():
    """The scope filter runs before the indexed path: filtered pools stay equal.

    Query ``token bucket`` has tokens {token, bucket}; the rows carry the exact
    overlap coefficients of that query (1.0, 1.0, 0.5, 0.0), so the fast path
    verifies the pool. The kind filter removes row 2 on both paths.
    """
    rows = [
        {"id": 1, "title": "token bucket", "content": "token bucket rate",
         "keyword_score": 1.0, "scope": {"kind": "project"}},
        {"id": 2, "title": "rate limit", "content": "rate limit token",
         "keyword_score": 1.0, "scope": {"kind": "technical"}},
        {"id": 3, "title": "vector index", "content": "token index",
         "keyword_score": 0.5, "scope": {"kind": "project"}},
        {"id": 4, "title": "memory", "content": "zzz nomatch",
         "keyword_score": 0.0, "scope": {"kind": "project"}},
    ]
    query = "token bucket"
    for scope in ({"kind": "project"}, {"kind": "technical"}, None):
        _both_paths(query, rows, call_kwargs={"scope": scope, "top_k": 10})
    # The filter actually removed something (otherwise the case is vacuous):
    # the project pool is rows 1, 3, 4 and ranks all three (top_k covers it).
    filtered, _ = _both_paths(
        query, rows, call_kwargs={"scope": {"kind": "project"}, "top_k": 10}
    )
    assert [r["id"] for r in filtered] == [1, 3, 4], (
        "the scope filter ran before ranking on both paths"
    )


def test_indexed_path_matches_with_invalidation_stage():
    """The opt-in invalidation stage applies identically on both paths.

    An invalidated top scorer sinks to 0.0 and stays in the pool; the indexed
    path must exclude it from the positive candidates exactly as the default
    path lets it sink, and the tail behaviour stays identical.
    """

    class FakeInvalidations:
        def __init__(self, invalidated):
            self.invalidated = set(invalidated)
            self.calls = 0

        def factors(self, items, *, now=None):
            self.calls += 1
            return [
                0.0 if item.get("id") in self.invalidated else 1.0
                for item in items
            ]

    rows = [
        {"id": 1, "title": "token bucket", "content": "token bucket rate",
         "keyword_score": 1.0},
        {"id": 2, "title": "rate limit", "content": "rate limit token",
         "keyword_score": 1.0},
        {"id": 3, "title": "vector index", "content": "token index",
         "keyword_score": 0.5},
        {"id": 4, "title": "memory graph", "content": "memory graph",
         "keyword_score": 0.0},
    ]
    query = "token bucket"
    off = _retriever(invalidations=FakeInvalidations({1}))
    on = _retriever(keyword_index=True, invalidations=FakeInvalidations({1}))
    default_results = off.smart_search(
        query, keyword_results=copy.deepcopy(rows), top_k=10
    )
    indexed_results = on.smart_search(
        query, keyword_results=copy.deepcopy(rows), top_k=10
    )
    assert default_results == indexed_results
    # The invalidated record sinks to the bottom and stays retrievable: the
    # zero-score tail keeps arrival order (ids 1 and 4 tie at 0.0).
    assert [r["id"] for r in indexed_results] == [2, 3, 1, 4], (
        "the invalidated top scorer sinks and the rest keeps its order"
    )
    assert by_id_value(indexed_results, 1, "hybrid_score") == 0.0
    # A stage whose factors leave {0.0, 1.0} is outside the fast path's exact
    # ordering contract: the indexed path must decline and run the default.
    class FractionalInvalidations:
        def factors(self, items, *, now=None):
            return [0.5 for _ in items]

    off_frac = _retriever(invalidations=FractionalInvalidations())
    on_frac = _retriever(keyword_index=True, invalidations=FractionalInvalidations())
    assert (
        off_frac.smart_search(query, keyword_results=copy.deepcopy(rows), top_k=10)
        == on_frac.smart_search(query, keyword_results=copy.deepcopy(rows), top_k=10)
    )


def test_indexed_path_matches_recency_tie_break():
    """The recency tie-break stays the branch's own on the indexed path.

    The index's own tie-break (stringified id asc among undated ties) is
    deliberately NOT the keyword branch's (stable arrival order): the pools
    below arrive undated rows in an order that contradicts id order, so a fast
    path that ranked by the index's key would invert the pair. ``top_k`` equals
    the hit count so the fast path actually engages, and byte equality here
    pins that the branch's sort -- not the index's ordering -- decides output.
    """
    query = "token bucket"
    # Dated tie: the newer instant leads regardless of id/arrival order
    # (id 2 arrives first but is older; id 1 arrives second and is newer).
    dated_pair = [
        {"id": 2, "title": "old fact", "content": "token bucket rate",
         "keyword_score": 1.0,
         TEMPORAL_METADATA_PREFIX: {"created_at": 100.0, "updated_at": None}},
        {"id": 1, "title": "new fact", "content": "token bucket rate",
         "keyword_score": 1.0,
         TEMPORAL_METADATA_PREFIX: TemporalFields(created_at=200.0, updated_at=None)},
    ]
    default_results, _ = _both_paths(query, dated_pair, call_kwargs={"top_k": 2})
    assert [r["id"] for r in default_results] == [1, 2], (
        "the dated tie leads by recency, and the fast path keeps it"
    )
    # Undated tie: arrival order leads (id 9 arrives before id 3), never
    # stringified-id order (which would put 3 first).
    undated_pair = [
        {"id": 9, "title": "undated a", "content": "token bucket rate",
         "keyword_score": 1.0},
        {"id": 3, "title": "undated b", "content": "token bucket rate",
         "keyword_score": 1.0},
    ]
    default_results, _ = _both_paths(query, undated_pair, call_kwargs={"top_k": 2})
    assert [r["id"] for r in default_results] == [9, 3], (
        "undated ties keep arrival order on both paths"
    )
    # A dated row outranks an undated one on the tied score.
    mixed = [undated_pair[0], dated_pair[1]]
    default_results, _ = _both_paths(query, mixed, call_kwargs={"top_k": 2})
    assert [r["id"] for r in default_results] == [1, 9], (
        "the dated row leads the undated one on the tied score"
    )


def test_abstention_parity_on_zero_overlap_and_empty_pools():
    """T30 abstention, empty pools and scored-less pools behave identically."""
    corpus = _seeded_corpus(50, 42)
    zero_overlap = _rows(corpus, "zzzznomatchqqqq")
    empty_query = _rows(corpus, "")
    stopword_query = _rows(corpus, "the and of de la")
    punctuation_query = _rows(corpus, "!!! ??? ...")
    for query, pool in (
        ("zzzznomatchqqqq", zero_overlap),
        ("", empty_query),
        ("the and of de la", stopword_query),
        ("!!! ??? ...", punctuation_query),
    ):
        default_results, indexed_results = _both_paths(
            query, pool, call_kwargs={"top_k": 10}
        )
        assert default_results == []
        assert indexed_results == []
    # Empty and None pools: identical on both paths.
    for pool in ([], None):
        off = _retriever()
        on = _retriever(keyword_index=True)
        assert off.smart_search("token", keyword_results=pool) == []
        assert on.smart_search("token", keyword_results=pool) == []
    # A pool with no scored rows keeps the previous output instead of
    # abstaining, identically on both paths.
    unscored = [
        {"id": 1, "title": "a", "content": "token bucket"},
        {"id": 2, "title": "b", "content": "token rate"},
    ]
    default_results, _ = _both_paths(
        "token", unscored, call_kwargs={"top_k": 10}
    )
    assert [r["id"] for r in default_results] == [1, 2]


def test_dedup_stage_is_ignored_identically_on_both_paths():
    """The keyword branch has no dedup stage; neither path calls it."""

    class CountingDedup:
        def __init__(self):
            self.calls = 0

        def keep_indices(self, views):
            self.calls += 1
            return list(range(len(views)))

    corpus = _seeded_corpus(60, 42)
    pool = _rows(corpus, "token bucket")
    off_dedup, on_dedup = CountingDedup(), CountingDedup()
    off = _retriever(dedup=off_dedup)
    on = _retriever(keyword_index=True, dedup=on_dedup)
    default_results = off.smart_search(
        "token bucket", keyword_results=copy.deepcopy(pool), top_k=10
    )
    indexed_results = on.smart_search(
        "token bucket", keyword_results=copy.deepcopy(pool), top_k=10
    )
    assert default_results == indexed_results
    assert off_dedup.calls == 0 and on_dedup.calls == 0


def test_explain_flag_produces_identical_score_parts():
    """The explanation travels the same way on both paths."""
    corpus = _seeded_corpus(60, 42)
    pool = _rows(corpus, "token bucket")
    default_results, indexed_results = _both_paths(
        "token bucket", pool, retriever_kwargs={"explain": True},
        call_kwargs={"top_k": 10}
    )
    assert default_results, "sanity: the pool ranked something"
    for result in default_results:
        assert "score_parts" in result
        assert set(result["score_parts"]) == {
            "keyword", "semantic", "rerank", "fusion",
            "memory_boost", "invalidation", "hybrid",
        }


# --- 2. the indexed path declines exactly when it must -------------------------


def test_scores_outside_the_overlap_contract_fall_back_identically():
    """Rows whose scores are not the index's exact overlap score: decline.

    The ``test_obsolete_ranking`` tied-pair shape (scores of 2.0 on identical
    content) is not producible by the overlap scorer, so the indexed path must
    decline and the default path must answer -- identically to the flag off.
    """
    tied = [
        {"id": 1, "title": "a", "content": "the project runs on python",
         "keyword_score": 2.0},
        {"id": 2, "title": "b", "content": "the project runs on python",
         "keyword_score": 2.0},
    ]
    default_results, _ = _both_paths(
        "the project runs", tied, call_kwargs={"top_k": 10}
    )
    assert [r["id"] for r in default_results] == [1, 2]
    # Negative scores: outside the index's non-negative overlap range.
    negative = [
        {"id": 1, "title": "a", "content": "token", "keyword_score": -0.5},
        {"id": 2, "title": "b", "content": "token", "keyword_score": 0.25},
    ]
    default_results, _ = _both_paths(
        "token", negative, call_kwargs={"top_k": 10}
    )
    assert [r["id"] for r in default_results] == [2, 1]
    # A mixed pool with one foreign score declines as a whole; the default
    # path still answers, foreign score included (the decline runs it).
    corpus = _seeded_corpus(40, 42)
    pool = _rows(corpus, "token bucket")
    pool[0] = dict(pool[0], keyword_score=7.0)
    default_results, _ = _both_paths("token bucket", pool, call_kwargs={"top_k": 10})
    assert default_results[0]["id"] == pool[0]["id"]
    assert default_results[0]["keyword_score"] == 7.0, (
        "the declined pool keeps the caller's scores untouched"
    )


def test_non_numeric_score_raises_the_same_error_on_both_paths():
    """The default path raises on a non-numeric score; the decline keeps it."""
    rows = [
        {"id": 1, "title": "a", "content": "token bucket", "keyword_score": "abc"},
    ]
    off = _retriever()
    on = _retriever(keyword_index=True)
    with pytest.raises(ValueError) as off_exc:
        off.smart_search("token", keyword_results=copy.deepcopy(rows), top_k=10)
    with pytest.raises(ValueError) as on_exc:
        on.smart_search("token", keyword_results=copy.deepcopy(rows), top_k=10)
    assert str(off_exc.value) == str(on_exc.value)


def test_malformed_rows_decline_identically():
    """A row the index refuses (non-string content) declines to the default."""
    rows = [
        {"id": 1, "title": "a", "content": 42, "keyword_score": 1.0},
        {"id": 2, "title": "b", "content": "token bucket", "keyword_score": 1.0},
    ]
    # The default path keeps the row (content is only read as a string by
    # stages that do not run here); the indexed path must decline and produce
    # the same answer.
    off = _retriever()
    on = _retriever(keyword_index=True)
    default_results = off.smart_search(
        "token", keyword_results=copy.deepcopy(rows), top_k=10
    )
    indexed_results = on.smart_search(
        "token", keyword_results=copy.deepcopy(rows), top_k=10
    )
    assert default_results == indexed_results


def test_pool_index_is_cached_keyed_by_pool_content():
    """The lifecycle pin: one index per pool content, reused across searches."""
    corpus_a = _seeded_corpus(80, 42)
    corpus_b = _seeded_corpus(80, 99)
    on = _retriever(keyword_index=True)
    pool_a1 = _rows(corpus_a, "token bucket")
    pool_a2 = _rows(corpus_a, "rate limit")  # same rows, different scores
    on.smart_search("token bucket", keyword_results=pool_a1, top_k=10)
    assert on._keyword_index_cache is not None, "the fast path built and cached"
    cached_index = on._keyword_index_cache[1]
    on.smart_search("rate limit", keyword_results=pool_a2, top_k=10)
    assert on._keyword_index_cache[1] is cached_index, (
        "the same pool content reuses the cached index across searches"
    )
    # A different pool replaces it; results stay identical throughout.
    pool_b = _rows(corpus_b, "token bucket")
    off = _retriever()
    assert off.smart_search(
        "token bucket", keyword_results=copy.deepcopy(pool_b), top_k=10
    ) == on.smart_search(
        "token bucket", keyword_results=copy.deepcopy(pool_b), top_k=10
    )
    assert on._keyword_index_cache[1] is not cached_index


def test_rows_are_never_mutated_by_either_path():
    corpus = _seeded_corpus(60, 42)
    pool = _rows(corpus, "token bucket")
    snapshot = copy.deepcopy(pool)
    off = _retriever()
    on = _retriever(keyword_index=True)
    off.smart_search("token bucket", keyword_results=pool, top_k=10)
    on.smart_search("token bucket", keyword_results=pool, top_k=10)
    assert pool == snapshot


def test_duplicate_id_rows_parity():
    """Two rows sharing an id stay separate results on both paths.

    The third row gives the fast path enough hits to engage (top_k 2): the
    duplicate pair outranks the single hit and both copies are returned,
    exactly as the default path returns them.
    """
    rows = [
        {"id": 1, "title": "a", "content": "token bucket", "keyword_score": 1.0},
        {"id": 1, "title": "b", "content": "token bucket", "keyword_score": 1.0},
        {"id": 3, "title": "c", "content": "token rate", "keyword_score": 1.0},
        {"id": 2, "title": "d", "content": "rate limit", "keyword_score": 0.0},
    ]
    default_results, _ = _both_paths("token", rows, call_kwargs={"top_k": 2})
    assert [r["id"] for r in default_results] == [1, 1]


# --- 3. the facade forwards the opt-in -----------------------------------------


def test_facade_forwards_keyword_index_to_the_retriever_it_constructs(
    tmp_path, monkeypatch
):
    for name in (
        "NAN_API_KEY", "NAN_PROVIDER", "JAI_CTX_PROVIDER", "NAN_EMBED_API_KEY",
        "NAN_RERANK_BASE_URL", "NAN_RERANK_API_KEY", "JAI_CTX_EMBED_API_KEY",
        "NAN_INVALIDATIONS_PATH", "NAN_MEMORY_GRAPH_PATH", "JAI_CTX_MODE",
        "JAI_CTX_WIKI_PATH", "JAI_CTX_SIDECAR_PATH", "JAI_CTX_STRICT", "NAN_STRICT",
        "RHIZOMA_PROVIDER", "RHIZOMA_MODE", "RHIZOMA_WIKI_PATH",
        "RHIZOMA_SIDECAR_PATH", "RHIZOMA_STRICT",
    ):
        monkeypatch.delenv(name, raising=False)
    env = {
        "JAI_CTX_MODE": "read",
        "JAI_CTX_WIKI_PATH": str(tmp_path / "wiki.json"),
        "JAI_CTX_SIDECAR_PATH": str(tmp_path / "provenance.json"),
    }
    default_facade = ContextRetrieval(env=env)
    assert default_facade.retrieval.keyword_index is False
    on_facade = ContextRetrieval(env=env, keyword_index=True)
    assert on_facade.retrieval.keyword_index is True
    # A caller-built retriever keeps full control: the facade adds nothing.
    custom = _retriever(keyword_index=True)
    facade = ContextRetrieval(env=env, retrieval=custom)
    assert facade.retrieval is custom


# --- 4. PRESERVE: the default path is exactly what it was -----------------------


def test_default_off_preserves_the_previous_behavior_exactly():
    """A hand-computed expected list, pinned against the flag-off path.

    Three rows, one dated-over-undated tie and one lower score, scores
    hand-computed as the exact overlap coefficients of ``token bucket``: the
    expected output below is what the keyword branch produced before the index
    existed. The flag-off retriever must reproduce it key for key, and the
    flag-on retriever must reproduce it too (top_k 3 lets the fast path
    engage: all three rows are hits).
    """
    rows = [
        # arrives first, dated older, id 2
        {"id": 2, "title": "old", "content": "token bucket rate",
         "keyword_score": 1.0,
         TEMPORAL_METADATA_PREFIX: {"created_at": 100.0, "updated_at": None}},
        # arrives second, undated, id 1 -- the dated row leads the tie
        {"id": 1, "title": "undated", "content": "token bucket rate",
         "keyword_score": 1.0},
        # lower score: never on a tie
        {"id": 3, "title": "partial", "content": "token zzz",
         "keyword_score": 0.5},
    ]
    expected_ids = [2, 1, 3]
    for kwargs in ({}, {"keyword_index": False}, {"keyword_index": True}):
        results = _retriever(**kwargs).smart_search(
            "token bucket", keyword_results=copy.deepcopy(rows), top_k=3
        )
        assert [r["id"] for r in results] == expected_ids
        for result in results:
            assert result["provider"] == "keyword"
            assert result["tier"] == "keyword"
            assert result["hybrid_score"] == result["keyword_score"]
            assert result["fusion_score"] == result["keyword_score"]
            assert set(result) == {
                "id", "title", "content", "keyword_score", "semantic_score",
                "rerank_score", "fusion_score", "hybrid_score", "provider", "tier",
            }