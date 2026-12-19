"""Opt-in semantic candidate expansion in ``SmartRetrieval.smart_search`` (S13).

Feature ``odd/tasks/product-evolution.md`` task E3, spec S13: with the new
arguments absent (the default) the output is byte-identical to today; when
present and the provider is semantic, the scope filter runs first, the corpus
rows are embedded through the shipped ``EmbeddingStore`` cache, the top
``expansion_limit`` rows by cosine that are not already candidates (deterministic
tie-break by id ascending) are merged into the candidate list, and the shipped
ranking stages then run unchanged; a provider failure degrades without raising,
keeping the shipped degraded path; no result-contract key is added or removed.

Rules pinned here, and nothing else:

* ``expansion_corpus=None`` (default), a ``KeywordProvider``/``None`` provider,
  or ``expansion_limit=0`` leaves the result byte-identical (JSON bytes, key
  order included) to the same call without the new arguments, on a fixture
  where the corpus would otherwise change the answer;
* with a corpus, a semantic provider and ``expansion_limit > 0``: the scope
  filter applies to the corpus rows FIRST -- a filtered-out row is never
  embedded (no id leak through ``provider.embedded``) and never scored; the
  top ``expansion_limit`` rows by cosine, excluding ids already present in
  ``keyword_results``, tie-break by id ascending, are merged before the shipped
  ranking stages;
* a merged row carries exactly ``id``, ``title``, ``content``: the shipped
  stages read a missing ``keyword_score`` as ``0.0`` (so expansion rows compete
  on the semantic signal alone), no extra key can leak into the frozen result
  contract, and the result contract keeps its ten keys and their order;
* ``expansion_limit=None`` defaults to the retriever's ``rerank_depth``;
* a provider failure during expansion degrades exactly like the shipped
  semantic degradation path: the unexpanded ranking is returned, the shipped
  ``degraded_reason`` contract holds, and nothing raises;
* empty candidates stay ``[]``; ``NAN_EXPLAIN`` parts stay valid;
* no new endpoint is contacted: every embed goes through the one provider and
  the shipped ``EmbeddingStore`` cache.

Stdlib only; every provider is a deterministic fake, no test opens a socket or
touches ``~/.engram``.
"""

import json
import os
import sys

import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(os.path.join(REPO, "src"))

from providers import KeywordProvider, Provider  # noqa: E402
from rhizoma_core import (  # noqa: E402
    SCORE_PARTS_FIELDS,
    SCORE_PARTS_KEY,
    SmartRetrieval,
)
from stores import EmbeddingStore, RerankStore  # noqa: E402

# The frozen result contract, in its documented key order.
CONTRACT_KEYS = [
    "id",
    "title",
    "content",
    "keyword_score",
    "semantic_score",
    "rerank_score",
    "fusion_score",
    "hybrid_score",
    "provider",
    "tier",
]


class VectorStubProvider(Provider):
    """Deterministic 2-dim embed over a fixed vocabulary; records every text.

    dim0 fires on ``isolation``, dim1 on ``worktree``, so cosine ranking is the
    same on every machine. ``embedded`` is how a test observes which texts
    actually reached the embedder -- the scope non-leak and the one-endpoint
    checks read it.
    """

    def __init__(self, fail: bool = False):
        self.embedded = []
        self.fail = fail

    def embed(self, texts, *, role="document"):
        if self.fail:
            raise ConnectionError("stub provider failure")
        self.embedded.extend(texts)
        return [
            [1.0 if "isolation" in t else 0.0, 1.0 if "worktree" in t else 0.0]
            for t in texts
        ]

    def rerank(self, query, docs):
        return []

    def is_available(self):
        return True

    def name(self):
        return "vector-stub"


def make_retrieval(provider=None, **kwargs):
    """A retriever with in-memory caches: no I/O at all."""
    return SmartRetrieval(
        provider=VectorStubProvider() if provider is None else provider,
        store=EmbeddingStore(cache_path=None),
        rerank_store=RerankStore(cache_path=None),
        **kwargs,
    )


def candidate(rid, content, keyword_score=0.5, **scope_fields):
    r = {"id": rid, "title": "t%d" % rid, "content": content, "keyword_score": keyword_score}
    if scope_fields:
        r["scope"] = scope_fields
    return r


QUERY = "worktree isolation"

# The candidate pool and the corpus. The corpus row 10 is NOT in the pool and
# has cosine 1.0 to the query, so with a corpus the answer changes: that is the
# fixture property the parity tests need ("the corpus would otherwise change
# the answer").
CANDIDATES = [
    candidate(1, "worktree isolation notes"),
    candidate(2, "unrelated alpha text"),
]
CORPUS = [
    candidate(10, "worktree isolation corpus doc"),
    candidate(2, "unrelated alpha text"),  # already a candidate id: excluded
]


def ids_of(results):
    return [r["id"] for r in results]


# --------------------------------------------------------------------------
# 1. The off conditions are byte-identical, on a fixture that would move.
# --------------------------------------------------------------------------


def test_off_conditions_are_byte_identical():
    retrieval = make_retrieval()
    baseline = retrieval.smart_search(QUERY, keyword_results=CANDIDATES)

    # Sanity: the fixture is one where the corpus WOULD change the answer.
    expanded = retrieval.smart_search(
        QUERY,
        keyword_results=CANDIDATES,
        expansion_corpus=CORPUS,
        expansion_limit=5,
    )
    assert json.dumps(expanded) != json.dumps(baseline), "fixture must move"

    # Every off condition reproduces the baseline bytes exactly.
    none_corpus = retrieval.smart_search(
        QUERY, keyword_results=CANDIDATES, expansion_corpus=None, expansion_limit=5
    )
    zero_limit = retrieval.smart_search(
        QUERY, keyword_results=CANDIDATES, expansion_corpus=CORPUS, expansion_limit=0
    )
    # Positional compatibility: the two new parameters sit after ``scope``.
    positional = retrieval.smart_search(QUERY, CANDIDATES, 10, None, None, None)

    assert json.dumps(none_corpus) == json.dumps(baseline)
    assert json.dumps(zero_limit) == json.dumps(baseline)
    assert json.dumps(positional) == json.dumps(baseline)


def test_keyword_provider_ignores_expansion():
    keyword = SmartRetrieval(
        provider=KeywordProvider(),
        store=EmbeddingStore(cache_path=None),
        rerank_store=RerankStore(cache_path=None),
    )
    baseline = keyword.smart_search(QUERY, keyword_results=CANDIDATES)
    with_corpus = keyword.smart_search(
        QUERY, keyword_results=CANDIDATES, expansion_corpus=CORPUS, expansion_limit=5
    )
    assert json.dumps(with_corpus) == json.dumps(baseline)


def test_scope_and_query_parity_across_a_representative_set():
    """Differential parity: several queries and scopes, off == baseline."""
    retrieval = make_retrieval()
    cases = [
        (QUERY, CANDIDATES, None),
        (QUERY, CANDIDATES, {"agent": "coder"}),
        ("isolation", CANDIDATES, None),
        ("unrelated", CANDIDATES, {}),
    ]
    for query, candidates, scope in cases:
        baseline = retrieval.smart_search(query, keyword_results=candidates, scope=scope)
        off = retrieval.smart_search(
            query, keyword_results=candidates, scope=scope, expansion_corpus=None
        )
        assert json.dumps(off) == json.dumps(baseline)


# --------------------------------------------------------------------------
# 2. Expansion merges the documented selection before the shipped stages.
# --------------------------------------------------------------------------


def test_expansion_merges_non_candidates_and_keeps_the_contract():
    retrieval = make_retrieval()
    results = retrieval.smart_search(
        QUERY,
        keyword_results=CANDIDATES,
        expansion_corpus=CORPUS,
        expansion_limit=5,
        top_k=5,
    )
    ids = ids_of(results)
    # The non-candidate corpus row entered the pool and the results.
    assert 10 in ids
    # The row whose id was already a candidate was not duplicated.
    assert ids.count(2) == 1
    # Every row keeps exactly the frozen contract keys, in order.
    for row in results:
        assert list(row.keys()) == CONTRACT_KEYS
    # A merged row competes on the semantic signal alone: its keyword_score is
    # the shipped default the stages read for a missing key.
    merged = next(r for r in results if r["id"] == 10)
    assert merged["keyword_score"] == 0.0
    assert merged["semantic_score"] > 0.0


def test_selection_takes_top_cosine_and_tie_breaks_by_id_ascending():
    retrieval = make_retrieval()
    # Three corpus rows, all cosine 1.0 to the query (all fire both dims): the
    # tie-break decides which single row merges at limit 1 -- the lowest id.
    tie_corpus = [
        candidate(20, "worktree isolation doc twenty"),
        candidate(10, "worktree isolation doc ten"),
        candidate(30, "worktree isolation doc thirty"),
    ]
    results = retrieval.smart_search(
        QUERY,
        keyword_results=CANDIDATES,
        expansion_corpus=tie_corpus,
        expansion_limit=1,
        top_k=10,
    )
    ids = ids_of(results)
    assert 10 in ids
    assert 20 not in ids
    assert 30 not in ids


def test_expansion_limit_default_is_rerank_depth():
    retrieval = make_retrieval(rerank_depth=1)
    results = retrieval.smart_search(
        QUERY,
        keyword_results=CANDIDATES,
        expansion_corpus=[
            candidate(10, "worktree isolation doc ten"),
            candidate(11, "worktree isolation doc eleven"),
            candidate(12, "worktree isolation doc twelve"),
        ],
        top_k=10,
    )
    ids = ids_of(results)
    # Only one merged row: the default limit is the retriever's rerank_depth.
    assert sorted(i for i in ids if i >= 10) == [10]


# --------------------------------------------------------------------------
# 3. The scope filter runs on the corpus FIRST: no embed, no leak.
# --------------------------------------------------------------------------


def test_scope_filter_applies_to_corpus_before_embedding():
    provider = VectorStubProvider()
    retrieval = make_retrieval(provider=provider)
    scoped_corpus = [
        candidate(10, "worktree isolation coder doc", agent="coder"),
        candidate(11, "worktree isolation researcher doc", agent="researcher"),
    ]
    results = retrieval.smart_search(
        QUERY,
        keyword_results=[candidate(1, "worktree isolation notes", agent="coder")],
        scope={"agent": "coder"},
        expansion_corpus=scoped_corpus,
        expansion_limit=5,
        top_k=10,
    )
    ids = ids_of(results)
    # The researcher row is filtered out: its id never surfaces...
    assert 11 not in ids
    # ...and its content never reached the embedder (no leak through the call).
    assert "worktree isolation researcher doc" not in provider.embedded
    # The coder row passed the filter and was embedded.
    assert "worktree isolation coder doc" in provider.embedded


# --------------------------------------------------------------------------
# 4. Provider failure degrades exactly like the shipped path.
# --------------------------------------------------------------------------


def test_provider_failure_degrades_like_the_shipped_path():
    failing = VectorStubProvider(fail=True)
    retrieval = make_retrieval(provider=failing)

    baseline = retrieval.smart_search(QUERY, keyword_results=CANDIDATES)
    with_corpus = retrieval.smart_search(
        QUERY,
        keyword_results=CANDIDATES,
        expansion_corpus=CORPUS,
        expansion_limit=5,
    )
    # No raise, and the unexpanded degradation path is byte-identical: the
    # shipped degraded_reason contract holds on every row. The degraded rows
    # carry the frozen contract keys plus the shipped degraded_reason (whose
    # position comes from the shipped row construction, not an append).
    assert json.dumps(with_corpus) == json.dumps(baseline)
    for row in with_corpus:
        assert row.get("degraded_reason") == "ConnectionError"
        assert set(row.keys()) == set(CONTRACT_KEYS) | {"degraded_reason"}
        assert SCORE_PARTS_KEY not in row


# --------------------------------------------------------------------------
# 5. Empty candidates stay empty; explain parts stay valid.
# --------------------------------------------------------------------------


def test_empty_candidates_stay_empty_with_a_corpus():
    retrieval = make_retrieval()
    assert retrieval.smart_search(QUERY, keyword_results=[], expansion_corpus=CORPUS, expansion_limit=5) == []
    assert retrieval.smart_search(QUERY, keyword_results=None, expansion_corpus=CORPUS, expansion_limit=5) == []


def test_explain_parts_stay_valid_with_expansion():
    retrieval = make_retrieval(explain=True)
    results = retrieval.smart_search(
        QUERY,
        keyword_results=CANDIDATES,
        expansion_corpus=CORPUS,
        expansion_limit=5,
        top_k=5,
    )
    for row in results:
        parts = row[SCORE_PARTS_KEY]
        assert list(parts.keys()) == list(SCORE_PARTS_FIELDS)
        # A merged row's explanation states the identity keyword signal.
        if row["id"] == 10:
            assert parts["keyword"] == 0.0


# --------------------------------------------------------------------------
# 6. One provider, one endpoint: no extra embed calls, cache-served queries.
# --------------------------------------------------------------------------


def test_expansion_contacts_no_new_endpoint_and_reuses_the_query_vector():
    provider = VectorStubProvider()
    retrieval = make_retrieval(provider=provider)
    retrieval.smart_search(
        QUERY,
        keyword_results=CANDIDATES,
        expansion_corpus=CORPUS,
        expansion_limit=5,
        top_k=5,
    )
    # The query was embedded exactly once across expansion + the semantic
    # stage: the second ask is a content-hash cache hit on the shipped store.
    assert provider.embedded.count(QUERY) == 1
    # Every embed went through the one provider the retriever holds.
    assert isinstance(retrieval.store, EmbeddingStore)
    assert retrieval.provider is provider