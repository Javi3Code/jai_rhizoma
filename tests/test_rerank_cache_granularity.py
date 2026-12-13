"""Rerank score cache at document granularity: one edit costs one score.

Motivation (docs/architecture-evolution/IMPROVEMENT_PROPOSALS.md, P1-6;
odd/tasks/advanced-retrieval.md, T7): the key used to cover the whole batch --
``sha256(json([fingerprint, query, documents]))`` -- so editing a single
document threw away every score in the batch and the whole list was reranked
again. With a wider candidate pool that block invalidation is paid on every
edit.

The key is now ``(provider fingerprint, query, one document's content hash)``:
a document whose text did not change keeps its score, and only the documents
this query has never seen are sent to the provider. Nothing else about the
contract changes -- the answer still has one ``{"index", "score"}`` entry per
document, in the caller's positions, so the ranking a warm cache serves is the
ranking a cold one would have produced.

Every test below uses an in-process stand-in for the rerank endpoint: no
network, and the fake scores each document from the query and the document it
was asked about, so a stale cache hit shows up as a wrong *number*, not merely
as a missing request. Every cache path is a tmp_path, so no test reads or
writes the real ~/.engram/ state directory.
"""

import hashlib
import json
import os
import sys

sys.path.append(os.path.abspath("src"))

from stores import RERANK_CACHE_VERSION, RerankStore, resolve_rerank_cache_path

QUERY = "how does the cache work"


class _FakeProvider:
    """Deterministic in-process rerank endpoint that records every request.

    ``batches`` holds the document list of each call, so "which documents were
    paid for" is observable through the public interface alone: no test looks
    inside the cache file's private shape to decide whether an entry was reused.
    """

    def __init__(self, order=None):
        self.batches = []
        self.order = order

    def name(self):
        return "fake"

    def rerank_fingerprint(self):
        return "fake:rerank:v1"

    @staticmethod
    def score(query, document):
        digest = hashlib.sha256(f"{query}|{document}".encode("utf-8")).hexdigest()
        return int(digest[:8], 16) / 0x100000000

    def rerank(self, query, documents):
        self.batches.append(list(documents))
        scored = [
            {"index": i, "score": self.score(query, document)}
            for i, document in enumerate(documents)
        ]
        if self.order is not None:
            # A permutation of the same items, as an endpoint may legitimately
            # return: the answer is ordered by score, the caller maps by index.
            scored = [scored[i] for i in self.order]
        return scored

    @property
    def calls(self):
        return len(self.batches)

    @property
    def documents_sent(self):
        return sum(len(batch) for batch in self.batches)


def _scores(answer):
    return [item["score"] for item in answer]


def _indices(answer):
    return [item["index"] for item in answer]


def _by_index(answer):
    """The answer as the caller consumes it: one score per document position."""
    return {item["index"]: item["score"] for item in answer}


# --- the point of the task: one edit, one score -----------------------------


def test_one_changed_document_sends_only_that_document(tmp_path):
    provider = _FakeProvider()
    store = RerankStore(cache_path=str(tmp_path / "rerank.json"))

    first = store.scores(provider, QUERY, ["alpha", "beta", "gamma"])
    second = store.scores(provider, QUERY, ["alpha", "beta edited", "gamma"])

    assert provider.calls == 2
    assert provider.batches[1] == ["beta edited"], (
        "the unchanged documents must not be reranked again"
    )
    assert len(second) == 3, "one entry per document"
    assert sorted(_indices(second)) == [0, 1, 2], (
        "indices address the caller's positions, not the subset that was sent"
    )
    assert _by_index(second)[0] == _by_index(first)[0]
    assert _by_index(second)[2] == _by_index(first)[2]
    assert _by_index(second)[1] == provider.score(QUERY, "beta edited")
    assert _by_index(second)[1] != _by_index(first)[1], (
        "a changed document keeps no stale score"
    )


def test_unchanged_documents_keep_their_scores_across_repeated_edits(tmp_path):
    provider = _FakeProvider()
    store = RerankStore(cache_path=str(tmp_path / "rerank.json"))
    corpus = ["one", "two", "three", "four", "five"]

    first = store.scores(provider, QUERY, corpus)
    assert provider.documents_sent == 5
    expected = _by_index(first)

    edited = list(corpus)
    for step, replacement in enumerate(["two (v2)", "four (v2)"], start=1):
        position = corpus.index(replacement.split(" ")[0])
        edited[position] = replacement
        expected[position] = provider.score(QUERY, replacement)
        answer = store.scores(provider, QUERY, edited)

        assert provider.documents_sent == 5 + step, "each edit costs exactly one document"
        assert _by_index(answer) == expected, (
            "the edited document gets its new score and every other one keeps its own"
        )


def test_editing_one_document_keeps_the_other_scores_without_a_request(tmp_path):
    """Removing a document needs no rerank at all: every remaining one is cached."""
    provider = _FakeProvider()
    store = RerankStore(cache_path=str(tmp_path / "rerank.json"))

    first = store.scores(provider, QUERY, ["alpha", "beta", "gamma"])
    assert provider.calls == 1

    answer = store.scores(provider, QUERY, ["alpha", "gamma"])

    assert provider.calls == 1, "the surviving documents were already scored"
    assert _indices(answer) == [0, 1]
    assert _scores(answer) == [first[0]["score"], first[2]["score"]]
    assert store.stats()["hits"] == 1
    assert store.stats()["misses"] == 1


def test_adding_a_document_scores_only_the_new_one(tmp_path):
    provider = _FakeProvider()
    store = RerankStore(cache_path=str(tmp_path / "rerank.json"))

    store.scores(provider, QUERY, ["alpha", "beta"])
    answer = store.scores(provider, QUERY, ["alpha", "beta", "delta"])

    assert provider.batches[1] == ["delta"]
    assert _indices(answer) == [0, 1, 2]
    assert answer[2]["score"] == provider.score(QUERY, "delta")


def test_positions_follow_the_callers_list_when_the_documents_are_reordered(tmp_path):
    """A cached score belongs to its document's content, not to a list position."""
    provider = _FakeProvider()
    store = RerankStore(cache_path=str(tmp_path / "rerank.json"))

    store.scores(provider, QUERY, ["alpha", "beta", "gamma"])
    answer = store.scores(provider, QUERY, ["gamma", "alpha", "beta"])

    assert provider.calls == 1, "reordering is not a new question"
    assert sorted(_indices(answer)) == [0, 1, 2]
    assert _by_index(answer) == {
        0: provider.score(QUERY, "gamma"),
        1: provider.score(QUERY, "alpha"),
        2: provider.score(QUERY, "beta"),
    }, "each score follows its content onto the caller's new positions"


def test_a_repeated_document_gets_one_entry_per_occurrence(tmp_path):
    provider = _FakeProvider()
    store = RerankStore(cache_path=str(tmp_path / "rerank.json"))

    answer = store.scores(provider, QUERY, ["same", "same"])

    assert _indices(answer) == [0, 1]
    assert _scores(answer) == [provider.score(QUERY, "same")] * 2
    cached = store.scores(provider, QUERY, ["same", "same"])
    assert provider.calls == 1
    assert cached == answer


def test_a_different_query_still_reranks_the_whole_list(tmp_path):
    provider = _FakeProvider()
    store = RerankStore(cache_path=str(tmp_path / "rerank.json"))
    documents = ["alpha", "beta", "gamma"]

    first = store.scores(provider, QUERY, documents)
    second = store.scores(provider, "a different question", documents)

    assert provider.calls == 2
    assert provider.batches[1] == documents, "a new query has scored nothing yet"
    assert _scores(second) != _scores(first)


# --- the contract: length, order, and copies --------------------------------


def test_identical_rerank_is_a_hit_with_the_same_length_and_order(tmp_path):
    provider = _FakeProvider()
    store = RerankStore(cache_path=str(tmp_path / "rerank.json"))
    documents = ["alpha", "beta", "gamma"]

    first = store.scores(provider, QUERY, documents)
    second = store.scores(provider, QUERY, documents)

    assert provider.calls == 1
    assert len(second) == len(documents), "one entry per document"
    assert second == first
    assert store.stats() == {"hits": 1, "misses": 1, "size": 1}


def test_the_endpoint_order_is_reproduced_by_a_warm_cache(tmp_path):
    """The caller indexes into the answer, and order is part of what it got."""
    provider = _FakeProvider(order=[2, 0, 1])
    store = RerankStore(cache_path=str(tmp_path / "rerank.json"))

    first = store.scores(provider, QUERY, ["alpha", "beta", "gamma"])
    second = store.scores(provider, QUERY, ["alpha", "beta", "gamma"])

    assert provider.calls == 1
    assert _indices(first) == [2, 0, 1]
    assert second == first


def test_returned_scores_are_independent_of_the_cached_copy(tmp_path):
    provider = _FakeProvider()
    store = RerankStore(cache_path=str(tmp_path / "rerank.json"))

    first = store.scores(provider, QUERY, ["alpha", "beta"])
    expected = [dict(item) for item in first]
    first[0]["score"] = -1.0

    assert store.scores(provider, QUERY, ["alpha", "beta"]) == expected


def test_empty_document_list_costs_nothing(tmp_path):
    provider = _FakeProvider()
    store = RerankStore(cache_path=str(tmp_path / "rerank.json"))

    assert store.scores(provider, QUERY, []) == []
    assert provider.calls == 0
    assert store.stats() == {"hits": 0, "misses": 0, "size": 0}


# --- the file: version, corruption, persistence, disabling ------------------


def test_a_new_process_on_the_same_file_keeps_document_granularity(tmp_path):
    cache_file = str(tmp_path / "rerank.json")
    provider = _FakeProvider()

    RerankStore(cache_path=cache_file).scores(provider, QUERY, ["alpha", "beta", "gamma"])
    assert provider.calls == 1

    answer = RerankStore(cache_path=cache_file).scores(
        provider, QUERY, ["alpha", "beta", "gamma edited"]
    )

    assert provider.batches[1] == ["gamma edited"], "the file is reused per document"
    assert _indices(answer) == [0, 1, 2]


def test_the_file_records_its_version(tmp_path):
    cache_file = tmp_path / "rerank.json"
    store = RerankStore(cache_path=str(cache_file))

    assert store.stats() == {"hits": 0, "misses": 0, "size": 0}
    store.scores(_FakeProvider(), QUERY, ["alpha"])

    written = json.loads(cache_file.read_text(encoding="utf-8"))
    assert written["version"] == RERANK_CACHE_VERSION
    assert isinstance(written["entries"], dict) and written["entries"]


def test_corrupt_cache_file_is_an_empty_cache_and_the_call_succeeds(tmp_path):
    cache_file = tmp_path / "rerank.json"
    cache_file.write_text("{not json at all", encoding="utf-8")
    provider = _FakeProvider()

    store = RerankStore(cache_path=str(cache_file))
    assert store.stats()["size"] == 0

    answer = store.scores(provider, QUERY, ["alpha", "beta"])

    assert _indices(answer) == [0, 1]
    assert provider.calls == 1
    assert json.loads(cache_file.read_text(encoding="utf-8")), "the cache repairs itself"


def test_a_whole_list_cache_file_from_an_older_version_is_ignored(tmp_path):
    """Backwards compatibility is not practical here: an old entry cannot be split.

    The previous key hashed the whole document list, so an old file records no
    per-document identity at all -- there is nothing to migrate. The file is
    read as an empty cache and rewritten in the current shape on the next miss.
    """
    cache_file = tmp_path / "rerank.json"
    cache_file.write_text(
        json.dumps({"some-old-key": [{"index": 0, "score": 0.5}]}), encoding="utf-8"
    )
    provider = _FakeProvider()

    store = RerankStore(cache_path=str(cache_file))
    assert store.stats()["size"] == 0

    answer = store.scores(provider, QUERY, ["alpha", "beta"])

    assert provider.calls == 1
    assert [item["score"] for item in answer] == [
        provider.score(QUERY, "alpha"),
        provider.score(QUERY, "beta"),
    ]
    assert json.loads(cache_file.read_text(encoding="utf-8"))["version"] == RERANK_CACHE_VERSION


def test_a_current_version_file_with_a_malformed_entry_is_an_empty_cache(tmp_path):
    cache_file = tmp_path / "rerank.json"
    cache_file.write_text(
        json.dumps(
            {
                "version": RERANK_CACHE_VERSION,
                "entries": {"query": {"scores": {"doc": "not a number"}, "order": []}},
            }
        ),
        encoding="utf-8",
    )

    assert RerankStore(cache_path=str(cache_file)).stats()["size"] == 0


def test_a_cache_entry_from_another_version_is_not_served(tmp_path):
    cache_file = tmp_path / "rerank.json"
    store = RerankStore(cache_path=str(cache_file))
    provider = _FakeProvider()
    store.scores(provider, QUERY, ["alpha", "beta"])

    written = json.loads(cache_file.read_text(encoding="utf-8"))
    written["version"] = RERANK_CACHE_VERSION + 1
    cache_file.write_text(json.dumps(written), encoding="utf-8")

    replay = RerankStore(cache_path=str(cache_file))
    assert replay.stats()["size"] == 0
    replay.scores(provider, QUERY, ["alpha", "beta"])
    assert provider.calls == 2


def test_in_memory_store_caches_per_document_and_writes_no_file(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    provider = _FakeProvider()
    store = RerankStore(cache_path=None)

    store.scores(provider, QUERY, ["alpha", "beta"])
    store.scores(provider, QUERY, ["alpha", "beta edited"])

    assert provider.batches[1] == ["beta edited"], "in-memory is still per document"
    assert list(tmp_path.iterdir()) == [], "no unasked file is created"


def test_disable_tokens_still_mean_in_memory(tmp_path):
    embeddings = str(tmp_path / "embeddings.json")
    for value in ("-", "off", " OFF "):
        assert resolve_rerank_cache_path(value, embedding_cache_path=embeddings) is None


# --- honesty: an unattributable answer is served but never stored -----------


class _UnusableAnswerProvider(_FakeProvider):
    """A provider whose indices do not address the documents it was sent."""

    def rerank(self, query, documents):
        self.batches.append(list(documents))
        return [{"index": 0, "score": self.score(query, documents[0])}]


def test_an_answer_that_cannot_be_attributed_is_returned_but_not_cached(tmp_path):
    provider = _UnusableAnswerProvider()
    store = RerankStore(cache_path=str(tmp_path / "rerank.json"))
    documents = ["alpha", "beta"]

    first = store.scores(provider, QUERY, documents)
    assert first == [{"index": 0, "score": provider.score(QUERY, "alpha")}]

    second = store.scores(provider, QUERY, documents)

    assert second == first, "an unusable answer is still what the caller asked for"
    assert provider.calls == 2, "and nothing about it was stored as a cached score"
    assert store.stats()["size"] == 0


def test_a_non_list_answer_is_returned_unchanged_and_not_cached(tmp_path):
    class _NoAnswerProvider(_FakeProvider):
        def rerank(self, query, documents):
            self.batches.append(list(documents))
            return {"unexpected": "shape"}

    provider = _NoAnswerProvider()
    store = RerankStore(cache_path=str(tmp_path / "rerank.json"))

    assert store.scores(provider, QUERY, ["alpha"]) == {"unexpected": "shape"}
    assert store.stats()["size"] == 0
