"""P3b: the exact inverted index over the shipped keyword scoring path.

The contract this suite pins, in one sentence per group:

* the index reproduces ``bench/run_benchmark.py::keyword_score`` **exactly**
  (same tokenizer, same distinct-token denominator, duplicates ignored), and
  orders hits by the documented tie-break (score desc, recency if provided,
  stringified id asc);
* abstention matches the shipped keyword branch: zero-overlap or empty-token
  queries return ``[]``;
* ``add`` is idempotent per id (re-adding replaces the entry and its postings),
  ``remove`` drops an id, malformed documents fail loudly with exact messages
  and leave the index unchanged;
* the index stays opt-in: the default retrieval path never imports it, and the
  only ``src/`` modules that may reference it are its sanctioned host,
  ``rhizoma_core.py`` (behind the ``keyword_index`` constructor flag and a
  lazy import inside the keyword branch), and the forwarding facade,
  ``rhizoma.py`` (constructor flag only, no import);
* nothing in the default retrieval path imports the index, and it ships in the
  wheel like every other ``src/`` module.
"""

import copy
import os
import random
import re
import subprocess
import sys

import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "src"))
sys.path.insert(0, os.path.join(REPO, "bench"))

from keyword_index import (  # noqa: E402
    STOPWORDS,
    TOKEN_RE,
    KeywordIndex,
    SearchHit,
    doc_instant,
    ranking_key,
    tokenize,
)
from run_benchmark import (  # noqa: E402
    STOPWORDS as BENCH_STOPWORDS,
    TOKEN_RE as BENCH_TOKEN_RE,
    keyword_score,
    tokenize as bench_tokenize,
)

VOCAB = (
    "token", "bucket", "rate", "limit", "memory", "vector", "index", "query",
    "rerank", "fusion", "embedding", "provider", "cache", "store", "graph",
)


def _seeded_corpus(size: int, seed: int) -> list[dict]:
    rng = random.Random(seed)
    docs = []
    for doc_id in range(1, size + 1):
        words = [rng.choice(VOCAB) for _ in range(rng.randint(3, 25))]
        docs.append({"id": doc_id, "title": f"note {doc_id}", "content": " ".join(words)})
    return docs


def _reference_ranking(query: str, docs: list[dict]) -> list[tuple]:
    """Exhaustive reference: keyword_score + the index's documented tie-break."""
    scored = [
        (ranking_key(d["id"], keyword_score(query, d), doc_instant(d)), d["id"],
         keyword_score(query, d))
        for d in docs
    ]
    scored.sort(key=lambda item: item[0])
    return [(doc_id, score) for _, doc_id, score in scored]


def _edge_queries() -> list[str]:
    return [
        "",                                # empty query -> abstention
        "the and of de la",                # stopwords only -> abstention
        "!!! ??? ...",                     # punctuation only -> abstention
        "zzzznomatchqqqq",                 # no overlap -> abstention
        "TOKEN bucket",                    # case must not matter
        "token token token",               # duplicate query tokens: one denominator
        "rate limit token bucket",         # ordinary overlapping query
        "query rerank fusion embedding",   # ordinary overlapping query
    ]


def _abstention_queries() -> list[str]:
    """The edge queries whose correct answer is [], not a ranked hit."""
    return _edge_queries()[:4]


# --- tokenizer identity -------------------------------------------------------


def test_tokenize_matches_the_bench_tokenizer():
    texts = [
        "", "The Quick BROWN fox!!", "de la al -- se", "abc_123 x9", "TOKENS",
        "punctuation, punctuation. punctuation!", "mixed Case 42 tokens_and_more",
    ]
    for text in texts:
        assert tokenize(text) == bench_tokenize(text)


def test_tokenizer_and_stopwords_are_the_bench_ones():
    assert TOKEN_RE.pattern == BENCH_TOKEN_RE.pattern
    assert STOPWORDS == BENCH_STOPWORDS


# --- exactness: scores and ordering vs the exhaustive reference ---------------


@pytest.mark.parametrize("seed", [42, 7])
def test_scores_are_exact_and_ordering_matches_the_reference(seed):
    docs = _seeded_corpus(40, seed)
    index = KeywordIndex(docs)
    queries = _seeded_corpus(6, seed + 1)  # reuse the generator for query text
    queries = [" ".join(d["content"].split()[:4]) for d in queries] + _edge_queries()
    for query in queries:
        expected_by_id = {d["id"]: keyword_score(query, d) for d in docs}
        hits = index.search(query, top_k=None)
        # Exact float equality of every score, through the public interface.
        assert {hit.id: hit.score for hit in hits} == {
            doc_id: score for doc_id, score in expected_by_id.items() if score > 0.0
        }
        # Ordering: score desc, documented tie-break; abstention on zero overlap.
        reference = _reference_ranking(query, docs)
        reference = [(doc_id, score) for doc_id, score in reference if score > 0.0]
        assert [(hit.id, hit.score) for hit in hits] == reference


def test_duplicate_tokens_in_query_and_document_count_once():
    docs = [
        {"id": 1, "title": "token token", "content": "token token token"},
        {"id": 2, "title": "other", "content": "bucket"},
    ]
    index = KeywordIndex(docs)
    hits = index.search("token token token")
    assert hits == [SearchHit(1, 1.0)]


def test_abstention_on_zero_overlap_empty_and_stopwords_queries():
    docs = _seeded_corpus(10, 42)
    index = KeywordIndex(docs)
    for query in _abstention_queries():
        assert index.search(query) == [], query
    # The reference would rank zero-score rows; the index abstains like the
    # shipped keyword branch (max score <= 0.0 -> []).
    assert any(keyword_score("zzzznomatchqqqq", d) == 0.0 for d in docs)


def test_empty_index_searches_to_empty():
    index = KeywordIndex()
    assert len(index) == 0
    assert 1 not in index
    assert index.search("token") == []
    index.add([{"id": 1, "title": "", "content": "token"}])
    assert index.search("token") == [SearchHit(1, 1.0)]


def test_documents_without_tokens_never_surface():
    docs = [
        {"id": 1, "title": "", "content": ""},
        {"id": 2, "title": "the and", "content": "de la"},  # stopwords only
        {"id": 3, "title": "real", "content": "token"},
    ]
    index = KeywordIndex(docs)
    assert index.search("token") == [SearchHit(3, 1.0)]
    assert index.search("the") == []


# --- ordering and tie-break ---------------------------------------------------


def test_ordering_is_deterministic_across_insertion_orders():
    docs = _seeded_corpus(30, 42)
    forward = KeywordIndex(docs)
    shuffled = docs[:]
    random.Random(99).shuffle(shuffled)
    backward = KeywordIndex(list(reversed(docs)))
    query = "token bucket rate"
    expected = [(hit.id, hit.score) for hit in forward.search(query)]
    assert [(hit.id, hit.score) for hit in backward.search(query)] == expected
    assert [(hit.id, hit.score) for hit in KeywordIndex(shuffled).search(query)] == expected


def test_tie_break_recency_first_then_id():
    # Same score, different recency: the newer record leads.
    docs = [
        {"id": 1, "title": "a", "content": "token", "updated_at": "2020-01-01T00:00:00"},
        {"id": 2, "title": "a", "content": "token", "updated_at": "2024-01-01T00:00:00"},
    ]
    index = KeywordIndex(docs)
    assert [hit.id for hit in index.search("token")] == [2, 1]
    # A dated record outranks an undated one on a tie.
    mixed = KeywordIndex([
        {"id": 5, "title": "a", "content": "token"},
        {"id": 6, "title": "a", "content": "token", "created_at": "2020-01-01T00:00:00"},
    ])
    assert [hit.id for hit in mixed.search("token")] == [6, 5]
    # Undated ties break by stringified id asc, whatever the insertion order.
    undated = [
        {"id": "b", "title": "a", "content": "token"},
        {"id": "a", "title": "a", "content": "token"},
        {"id": "c", "title": "a", "content": "token"},
    ]
    first = KeywordIndex(undated).search("token")
    second = KeywordIndex(list(reversed(undated))).search("token")
    assert [hit.id for hit in first] == ["a", "b", "c"]
    assert [hit.id for hit in second] == [hit.id for hit in first]


def test_recency_prefers_updated_at_and_rejects_unparseable_values():
    docs = [
        {"id": 1, "title": "a", "content": "token", "created_at": "2020-01-01T00:00:00",
         "updated_at": "2024-01-01T00:00:00"},
        {"id": 2, "title": "a", "content": "token", "updated_at": "not-a-date"},
    ]
    index = KeywordIndex(docs)
    # id 1 carries a usable instant; id 2's unparseable value is treated as absent,
    # so id 1 (dated) leads the tie and id 2 falls to the id tie-break.
    assert [hit.id for hit in index.search("token")] == [1, 2]
    assert doc_instant(docs[0]) == doc_instant(docs[1]) or doc_instant(docs[1]) is None


# --- top_k --------------------------------------------------------------------


def test_top_k_slices_the_ranked_hits():
    docs = _seeded_corpus(20, 42)
    index = KeywordIndex(docs)
    query = "token bucket rate limit"
    full = index.search(query)
    assert full
    assert index.search(query, top_k=2) == full[:2]
    assert index.search(query, top_k=10_000) == full
    assert index.search(query, top_k=1) == full[:1]


@pytest.mark.parametrize("bad", [0, -1, True, "3", 1.5])
def test_invalid_top_k_is_loud(bad):
    index = KeywordIndex([{"id": 1, "title": "", "content": "token"}])
    with pytest.raises(ValueError) as excinfo:
        index.search("token", top_k=bad)
    assert str(excinfo.value) == (
        f"keyword_index top_k must be a positive integer or None, got {bad!r}"
    )


# --- partial-selection equivalence: the optimization's exactness contract ------


def _reference_search(index: KeywordIndex, query: str, top_k):
    """Full-sort reference: the pre-optimization search algorithm, verbatim.

    Counts the query tokens' postings, sorts the entire hit set by
    ``ranking_key`` and slices to ``top_k`` -- the algorithm the optimized
    search replaced. The differential tests below pin the optimized path
    against it, so any divergence in counting, ranking, tie-break or slicing
    fails here. It reads the index's own postings and instants on purpose:
    the reference must reproduce the pre-optimization hit-set order exactly,
    including the tie order for stringified-id collisions.
    """
    query_tokens = list(dict.fromkeys(tokenize(query)))
    if not query_tokens:
        return []
    hits: dict = {}
    for token in query_tokens:
        for doc_id in index._postings.get(token, ()):
            hits[doc_id] = hits.get(doc_id, 0) + 1
    if not hits:
        return []
    denominator = len(query_tokens)
    ranked = sorted(
        (
            (ranking_key(doc_id, count / denominator, index._instants.get(doc_id)),
             doc_id, count / denominator)
            for doc_id, count in hits.items()
        ),
        key=lambda item: item[0],
    )
    results = [SearchHit(doc_id, score) for _, doc_id, score in ranked]
    return results[:top_k] if top_k is not None else results


def _exhaustive_top_k(query: str, docs: list[dict], top_k):
    """Independent reference: keyword_score over the whole corpus, then slice.

    Shares no code with the index: it re-scores every document with the shipped
    ``keyword_score`` and ranks with the index's documented tie-break, dropping
    zero-score rows (the index abstains on them) before slicing to ``top_k``.
    """
    scored = []
    for doc in docs:
        score = keyword_score(query, doc)
        scored.append(
            (ranking_key(doc["id"], score, doc_instant(doc)), doc["id"], score)
        )
    scored.sort(key=lambda item: item[0])
    rows = [(doc_id, score) for _, doc_id, score in scored if score > 0.0]
    return rows[:top_k] if top_k is not None else rows


def _mixed_id_corpus(seed: int, size: int) -> list[dict]:
    """Seeded corpus mixing int and str ids, recency, and duplicate tokens."""
    rng = random.Random(seed)
    docs = []
    for i in range(1, size + 1):
        words = [rng.choice(VOCAB) for _ in range(rng.randint(1, 15))]
        doc = {"id": i, "title": f"note {i}", "content": " ".join(words)}
        if i % 4 == 0:
            doc["updated_at"] = "2020-01-01T00:00:00"
        if i % 5 == 0:
            doc["updated_at"] = "2024-06-01T12:00:00"
        docs.append(doc)
    # A stringified-id collision pair: int 900 and str "900" share every
    # ranking_key component, so the tie-break below the score is the only thing
    # separating them -- the exact case the partial path must not reorder.
    docs.append({"id": 900, "title": "collide", "content": "token bucket rate"})
    docs.append({"id": "900", "title": "collide", "content": "token bucket rate"})
    return docs


@pytest.mark.parametrize("seed", [42, 7, 1234])
def test_partial_selection_is_byte_identical_to_the_full_sort(seed):
    """Every top_k value: the optimized search equals the full-sort reference.

    Covers the edges the optimization touches -- top_k None, 1, small, the hit
    set size, above it, and far above -- plus duplicate query tokens,
    abstention queries and stringified-id collisions, on seeded random corpora.
    """
    docs = _mixed_id_corpus(seed, 60)
    index = KeywordIndex(docs)
    rng = random.Random(seed + 1)
    queries = [
        " ".join(rng.choice(VOCAB) for _ in range(rng.randint(1, 4)))
        for _ in range(10)
    ]
    queries += [
        "token token token", "TOKEN bucket", "", "the and of",
        "!!! ???", "zzzznomatchqqqq",
    ]
    n = len(docs)
    for query in queries:
        for top_k in (None, 1, 2, 3, 5, n, n + 10, 1000):
            expected = _reference_search(index, query, top_k)
            assert index.search(query, top_k=top_k) == expected, (query, top_k)


@pytest.mark.parametrize("seed", [42, 7])
def test_partial_selection_matches_the_exhaustive_scorer(seed):
    """Independent check: index top_k == keyword_score top_k, every edge.

    The reference re-scores the whole corpus with the shipped scorer, so a
    counting, ranking or slicing divergence in the index fails here too --
    with no shared code between the two arms.
    """
    docs = _seeded_corpus(40, seed)
    index = KeywordIndex(docs)
    rng = random.Random(seed + 2)
    queries = [
        " ".join(rng.choice(VOCAB) for _ in range(rng.randint(1, 4)))
        for _ in range(8)
    ]
    queries += _edge_queries()
    n = len(docs)
    for query in queries:
        for top_k in (None, 1, 2, 5, n, n + 10):
            assert index.search(query, top_k=top_k) == _exhaustive_top_k(
                query, docs, top_k
            ), (query, top_k)


def test_tie_order_under_stringified_id_collisions_is_preserved():
    """The one ranking_key tie: equal stringified ids keep the hit-set order.

    int 1 and str "1" produce identical ranking keys, so the tie-break below
    the score is the hit set's own order -- the stable full sort's order. The
    partial path must not reorder them (a heap selection without a position
    tie-break would). The dated pair leads; within each pair the order is the
    hit set's, asserted as sets because set-iteration order is not part of the
    documented contract.
    """
    docs = [
        {"id": 1, "title": "a", "content": "token"},
        {"id": "1", "title": "a", "content": "token"},
        {"id": 2, "title": "a", "content": "token", "updated_at": "2024-01-01T00:00:00"},
        {"id": "2", "title": "a", "content": "token", "updated_at": "2024-01-01T00:00:00"},
    ]
    index = KeywordIndex(docs)
    for top_k in (None, 1, 2, 3, 4, 10):
        assert index.search("token", top_k=top_k) == _reference_search(
            index, "token", top_k
        )
    hits = index.search("token")
    assert {hit.id for hit in hits[:2]} == {2, "2"}  # dated pair leads
    assert {hit.id for hit in hits[2:]} == {1, "1"}  # undated pair follows


# --- add / replace / remove ---------------------------------------------------


def test_readding_an_id_replaces_the_entry_and_postings():
    index = KeywordIndex([{"id": 1, "title": "old", "content": "alpha beta"}])
    assert index.search("alpha") == [SearchHit(1, 1.0)]
    index.add([{"id": 1, "title": "new", "content": "gamma"}])
    assert index.search("alpha") == []
    assert index.search("beta") == []
    assert index.search("gamma") == [SearchHit(1, 1.0)]
    assert len(index) == 1


def test_readd_within_one_call_lets_the_last_duplicate_win():
    index = KeywordIndex()
    index.add([
        {"id": 1, "title": "x", "content": "alpha"},
        {"id": 1, "title": "x", "content": "omega"},
    ])
    assert index.search("alpha") == []
    assert index.search("omega") == [SearchHit(1, 1.0)]


def test_remove_drops_the_id_and_its_postings():
    docs = [
        {"id": 1, "title": "a", "content": "token bucket"},
        {"id": 2, "title": "b", "content": "token rate"},
    ]
    index = KeywordIndex(docs)
    assert index.remove(1) is True
    assert 1 not in index
    assert len(index) == 1
    assert index.search("bucket") == []
    # q = {token} (one distinct token); doc 2 holds it -> 1/1.
    assert index.search("token") == [SearchHit(2, 1.0)]
    # q = {token, rate, limit}: doc 2 holds two of the three -> 2/3.
    assert index.search("token rate limit") == [SearchHit(2, 2 / 3)]
    assert index.remove(1) is False
    assert index.remove("never-added") is False


def test_malformed_documents_fail_loudly_with_exact_messages():
    index = KeywordIndex()
    with pytest.raises(TypeError) as excinfo:
        index.add([["not", "a", "mapping"]])
    assert str(excinfo.value) == "keyword_index document must be a mapping, got list"

    with pytest.raises(TypeError) as excinfo:
        index.add(["string-document"])
    assert str(excinfo.value) == "keyword_index document must be a mapping, got str"

    with pytest.raises(ValueError) as excinfo:
        index.add([{"title": "no id", "content": "token"}])
    assert str(excinfo.value) == "keyword_index document is missing required key 'id'"

    with pytest.raises(TypeError) as excinfo:
        index.add([{"id": 1, "title": 42, "content": "token"}])
    assert str(excinfo.value) == (
        "keyword_index document 1 field 'title' must be a string, got int"
    )

    with pytest.raises(TypeError) as excinfo:
        index.add([{"id": 2, "title": "ok", "content": None}])
    assert str(excinfo.value) == (
        "keyword_index document 2 field 'content' must be a string, got NoneType"
    )

    with pytest.raises(TypeError) as excinfo:
        index.add([{"id": [1, 2], "title": "", "content": "token"}])
    assert str(excinfo.value) == "keyword_index document id must be hashable, got list"

    with pytest.raises(TypeError) as excinfo:
        index.add(None)
    assert str(excinfo.value) == (
        "keyword_index add() requires an iterable of documents, got NoneType"
    )

    with pytest.raises(TypeError) as excinfo:
        index.add("abc")
    assert str(excinfo.value) == (
        "keyword_index add() requires an iterable of documents, got str"
    )

    with pytest.raises(TypeError) as excinfo:
        KeywordIndex([{"id": 1}]).search(42)
    assert str(excinfo.value) == "keyword_index query must be a string, got int"


def test_a_malformed_document_in_a_batch_leaves_the_index_unchanged():
    index = KeywordIndex([{"id": 1, "title": "a", "content": "alpha"}])
    with pytest.raises(ValueError):
        index.add([{"id": 2, "title": "b", "content": "beta"}, {"title": "no id"}])
    assert len(index) == 1
    assert index.search("beta") == []
    assert index.search("alpha") == [SearchHit(1, 1.0)]


# --- input hygiene -------------------------------------------------------------


def test_input_documents_are_never_mutated():
    docs = [
        {"id": 1, "title": "a", "content": "token bucket", "updated_at": "2024-01-01T00:00:00"},
        {"id": 2, "title": "b", "content": "token rate"},
    ]
    snapshot = copy.deepcopy(docs)
    index = KeywordIndex(docs)
    index.search("token")
    index.add([{"id": 3, "title": "c", "content": "token"}])
    index.remove(1)
    index.search("token")
    assert docs == snapshot
    assert all(set(d) == {"id", "title", "content"} | ({"updated_at"} if d["id"] == 1 else set())
               for d in docs)


def test_repeated_searches_are_identical():
    docs = _seeded_corpus(25, 42)
    index = KeywordIndex(docs)
    query = "token bucket rate"
    first = index.search(query)
    for _ in range(5):
        assert index.search(query) == first


# --- import hygiene: the index is opt-in ---------------------------------------


def test_default_retrieval_path_does_not_import_the_index():
    code = (
        "import sys; "
        "import rhizoma_core, providers, stores, fusion, tiering, gating; "
        "sys.exit(1 if 'keyword_index' in sys.modules else 0)"
    )
    env = dict(os.environ, PYTHONPATH=os.path.join(REPO, "src"))
    result = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True)
    assert result.returncode == 0, result.stderr.decode()


def test_keyword_index_is_referenced_only_by_its_opt_in_host():
    """The opt-in contract: the index is referenced only by the retrieval core
    (``rhizoma/core/rhizoma_core.py``, the sanctioned host that imports it lazily
    behind the ``keyword_index`` flag -- the runtime test above pins that importing
    the retrieval path never loads the index unless the flag routes a search
    through it), the facade (``rhizoma/facade.py``, which only
    forwards the constructor flag and imports nothing), and the candidate
    store adapters (``rhizoma/core/candidate_store.py``, the second sanctioned host: the
    store-level opt-in flag imports it lazily inside the opt-in branch, so
    the default candidate path never loads it either -- ontological-perf T1).
    No other module may touch it, so the index stays a construct-the-index
    tool everywhere else. The walk is recursive since the package architecture
    (T2/S2, slice 2): the sanctioned hosts live under ``src/rhizoma/`` now."""
    src_dir = os.path.join(REPO, "src")
    sanctioned = {
        os.path.join("rhizoma", "core", "rhizoma_core.py"),
        os.path.join("rhizoma", "facade.py"),
        os.path.join("rhizoma", "core", "candidate_store.py"),
    }
    referencing = []
    for root, dirs, files in os.walk(src_dir):
        dirs[:] = [d for d in dirs if d != "__pycache__"]
        for name in sorted(files):
            if not name.endswith(".py") or name == "keyword_index.py":
                continue
            with open(os.path.join(root, name), encoding="utf-8") as fh:
                source = fh.read()
            if "keyword_index" in source:
                referencing.append(os.path.relpath(os.path.join(root, name), src_dir))
    assert set(referencing) <= sanctioned, (
        "only the sanctioned opt-in host and the forwarding facade may "
        f"reference the index, got: {referencing}"
    )


# --- the bench's built-in correctness check ------------------------------------


def test_keyword_index_bench_reports_correctness_and_exits_zero():
    import keyword_index_bench

    rc = keyword_index_bench.main(
        ["--sizes", "500", "--queries", "3", "--top-k", "5", "--seed", "42"]
    )
    assert rc == 0


def test_keyword_index_bench_refuses_invalid_sizes():
    import keyword_index_bench

    with pytest.raises(ValueError):
        keyword_index_bench.parse_sizes("0,500")
    with pytest.raises(ValueError):
        keyword_index_bench.parse_sizes("not-a-size")
