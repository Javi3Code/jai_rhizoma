"""Rerank cache journaling: one JSONL line per new entry, not a whole file.

Motivation (odd/tasks/search-embed-rerank-optimization.md, T3 / S1): the rerank
cache re-serialised the whole versioned envelope on every miss, so the cost of
storing one new entry grew with everything already stored. The store now reuses
the embedding cache's journal pattern -- one JSONL line per new entry appended
beside the snapshot, replayed in order on load (last entry wins), folded back
into the snapshot past a threshold -- so a journaled cache reads back exactly
like a non-journaled one and existing cache files keep loading unchanged.

Every test here drives the store through its public interface -- ``scores()``,
``stats()``, the constructor -- and inspects only the two files the store
documents: the snapshot and its journal. Cache paths are ``tmp_path``, so
nothing reads or writes the real ``~/.engram/`` state directory.
"""

import hashlib
import json
import os
import sys

import pytest

sys.path.append(os.path.abspath("src"))

import stores  # noqa: E402
from stores import (  # noqa: E402
    EMBED_CACHE_JOURNAL_SUFFIX,
    RERANK_CACHE_VERSION,
    RerankStore,
)

QUERY = "how does the cache work"


class _FakeProvider:
    """Deterministic in-process rerank endpoint that records every request."""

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
            scored = [scored[i] for i in self.order]
        return scored

    @property
    def calls(self):
        return len(self.batches)


def _cache(tmp_path):
    return tmp_path / "rerank.json"


def _journal(store):
    assert store.cache_path is not None
    return store.cache_path.with_name(
        store.cache_path.name + EMBED_CACHE_JOURNAL_SUFFIX
    )


def _journal_lines(store):
    path = _journal(store)
    if not path.exists():
        return []
    lines = [
        line for line in path.read_text(encoding="utf-8").splitlines() if line.strip()
    ]
    # The version stamp is a header first line, not an entry: skip it so entry
    # counts keep their meaning (one line per stored entry).
    if lines and store._is_journal_header(lines[0]):
        lines = lines[1:]
    return lines


def _journaled(tmp_path, compact_entries=None, journal_from=0):
    """A rerank store whose new entries go to the journal.

    The journal threshold is a store setting, not a public constructor argument
    (the signature must not change), so the test pins it the way an operator
    would: on the instance, before the first write. ``journal_from=0`` journals
    from the first entry (no snapshot until compaction); ``journal_from=1``
    writes the first entry as the flat snapshot and journals every later one.
    """
    store = RerankStore(str(_cache(tmp_path)))
    store.journal_from_entries = journal_from
    if compact_entries is not None:
        store.compact_entries = compact_entries
    return store


# --- (a) a journaled cache reads back exactly like a non-journaled one ------


def test_a_journaled_cache_serves_the_same_scores_as_a_whole_file_cache(tmp_path):
    """The journal is a write path, never a different answer."""
    provider = _FakeProvider()
    journaled = _journaled(tmp_path)
    whole_file = RerankStore(str(tmp_path / "flat.json"))

    documents = ["alpha", "beta", "gamma", "delta"]
    served_journaled = journaled.scores(provider, QUERY, documents)
    served_whole_file = whole_file.scores(provider, QUERY, documents)

    assert served_journaled == served_whole_file, (
        "a journaled miss answers exactly what a whole-file rewrite answers"
    )
    assert _journal(journaled).exists(), "the journaled store really journaled"
    assert not _journal(whole_file).exists(), "the reference store rewrote whole files"

    # A partial hit over the journal: one edited document costs one score.
    edited = list(documents)
    edited[1] = "beta edited"
    partial = journaled.scores(provider, QUERY, edited)
    reference = whole_file.scores(provider, QUERY, edited)
    assert partial == reference
    # The answer is indexed by ``index``, not by position: the edited document
    # carries its own new score, every other one keeps the score it had.
    by_index = {item["index"]: item["score"] for item in partial}
    assert by_index[1] == _FakeProvider.score(QUERY, "beta edited")
    assert by_index[1] != _FakeProvider.score(QUERY, "beta")
    for position in (0, 2, 3):
        assert by_index[position] == served_whole_file[position]["score"]


def test_a_new_entry_appends_one_line_and_leaves_the_snapshot_untouched(tmp_path):
    """The bytes one entry costs must stop depending on the cache's size."""
    store = _journaled(tmp_path, journal_from=1)
    provider = _FakeProvider()

    first = store.scores(provider, QUERY, ["alpha", "beta"])
    snapshot = store.cache_path.read_bytes()
    assert json.loads(snapshot.decode("utf-8"))["version"] == RERANK_CACHE_VERSION
    assert not _journal(store).exists(), "the first entry wrote the flat snapshot"

    second = store.scores(provider, QUERY + "?", ["gamma"])

    assert store.cache_path.read_bytes() == snapshot, (
        "a new entry must not rewrite everything already stored"
    )
    lines = [json.loads(line) for line in _journal_lines(store)]
    assert len(lines) == 1, "one new entry is one journal line"
    assert set(lines[0]) == {"k", "v"}, "the line carries exactly one entry"

    reloaded = RerankStore(str(_cache(tmp_path)))
    fresh = _FakeProvider()
    assert reloaded.scores(fresh, QUERY, ["alpha", "beta"]) == first
    assert reloaded.scores(fresh, QUERY + "?", ["gamma"]) == second
    assert fresh.calls == 0, "the journal is part of the cache, not a side note"
    assert reloaded.stats() == {"hits": 2, "misses": 0, "size": 2}


def test_a_cold_start_from_the_journal_alone_serves_everything(tmp_path):
    """With no snapshot yet, the journal is the whole cache."""
    store = _journaled(tmp_path)
    provider = _FakeProvider()
    stored = store.scores(provider, QUERY, ["alpha", "beta", "gamma"])

    assert not store.cache_path.exists(), "journal mode wrote no snapshot yet"
    assert len(_journal_lines(store)) == 1

    reloaded = RerankStore(str(_cache(tmp_path)))
    fresh = _FakeProvider()
    assert reloaded.scores(fresh, QUERY, ["alpha", "beta", "gamma"]) == stored
    assert fresh.calls == 0
    assert reloaded.stats() == {"hits": 1, "misses": 0, "size": 1}


# --- (b) existing non-journaled files still load ----------------------------


def test_a_legacy_non_journaled_file_loads_unchanged(tmp_path):
    """The tolerant reader: a plain v2 envelope with no journal beside it."""
    cache_file = _cache(tmp_path)
    provider = _FakeProvider()
    documents = ["alpha", "beta", "gamma"]
    expected = provider.rerank(QUERY, documents)
    cache_file.write_text(
        json.dumps(
            {
                "version": RERANK_CACHE_VERSION,
                "entries": {
                    RerankStore._entry_key("fake:rerank:v1", QUERY): {
                        "scores": {
                            RerankStore._doc_key(doc): item["score"]
                            for doc, item in zip(documents, expected)
                        },
                        "order": [RerankStore._doc_key(doc) for doc in documents],
                    }
                },
            }
        ),
        encoding="utf-8",
    )

    store = RerankStore(str(cache_file))
    assert store.stats() == {"hits": 0, "misses": 0, "size": 1}
    assert store.scores(_FakeProvider(), QUERY, documents) == expected
    assert not _journal(store).exists(), "a hit writes nothing"

    # The legacy file keeps loading after a journaled append beside it: the
    # snapshot is replayed first, the journal over it.
    journaled = _journaled(tmp_path)
    added = journaled.scores(_FakeProvider(), QUERY + "?", ["delta"])
    assert len(_journal_lines(journaled)) == 1
    replay = RerankStore(str(cache_file))
    fresh = _FakeProvider()
    assert replay.scores(fresh, QUERY, documents) == expected
    assert replay.scores(fresh, QUERY + "?", ["delta"]) == added
    assert fresh.calls == 0


def test_a_legacy_file_is_rewritten_whole_while_it_is_small(tmp_path):
    """Below the journal threshold the flat single-file shape is kept."""
    cache_file = _cache(tmp_path)
    cache_file.write_text(
        json.dumps({"version": RERANK_CACHE_VERSION, "entries": {}}), encoding="utf-8"
    )
    store = RerankStore(str(cache_file))

    store.scores(_FakeProvider(), QUERY, ["alpha"])

    assert not _journal(store).exists(), "a small cache keeps the flat single file"
    written = json.loads(cache_file.read_text(encoding="utf-8"))
    assert written["version"] == RERANK_CACHE_VERSION
    assert len(written["entries"]) == 1


# --- (c) compaction keeps the file bounded ----------------------------------


def test_compaction_folds_the_journal_back_and_bounds_the_file(tmp_path):
    store = _journaled(tmp_path, compact_entries=3, journal_from=1)
    provider = _FakeProvider()
    store.scores(provider, QUERY, ["seed"])
    snapshot_before = store.cache_path.read_bytes()

    for i in range(2):
        store.scores(provider, f"query {i}", [f"doc {i}"])
    assert len(_journal_lines(store)) == 2
    assert store.cache_path.read_bytes() == snapshot_before, (
        "no rewrite before the threshold"
    )

    store.scores(provider, "query 2", ["doc 2"])

    assert not _journal(store).exists(), "compaction empties the journal"
    folded = json.loads(store.cache_path.read_text(encoding="utf-8"))
    assert folded["version"] == RERANK_CACHE_VERSION
    assert len(folded["entries"]) == 4, "the snapshot now holds every entry"

    reloaded = RerankStore(str(_cache(tmp_path)))
    fresh = _FakeProvider()
    assert reloaded.scores(fresh, QUERY, ["seed"]) is not None
    for i in range(3):
        assert reloaded.scores(fresh, f"query {i}", [f"doc {i}"]) is not None
    assert fresh.calls == 0, "nothing is re-scored after the compaction"
    assert store.stats()["size"] == 4


def test_a_compacted_snapshot_equals_the_full_rewrite_of_the_same_content(tmp_path):
    """Byte-compatibility: the logical file is what a whole-file cache wrote."""
    queries = [f"query number {i}" for i in range(6)]
    documents = ["alpha", "beta", "gamma"]

    incremental = _journaled(tmp_path, compact_entries=5, journal_from=1)
    whole_file = RerankStore(str(tmp_path / "flat.json"))
    for query in queries:
        incremental.scores(_FakeProvider(), query, documents)
        whole_file.scores(_FakeProvider(), query, documents)

    assert not _journal(incremental).exists()
    assert json.loads(incremental.cache_path.read_text(encoding="utf-8")) == json.loads(
        whole_file.cache_path.read_text(encoding="utf-8")
    ), "a compacted file is the same cache a full rewrite would have written"


# --- (d) a crash mid-write leaves a recoverable journal ---------------------


def test_a_torn_journal_line_from_a_crash_is_dropped_and_the_rest_replays(tmp_path):
    """A process killed mid-append leaves one truncated line; the cache survives.

    The torn state is the one a killed process leaves on disk: the intact lines
    of the journal, then the half-written line of the append that never
    finished -- no trailing newline, not valid JSON.
    """
    provider = _FakeProvider()
    alpha_key = RerankStore._doc_key("alpha")
    beta_key = RerankStore._doc_key("beta")
    entry_key = RerankStore._entry_key("fake:rerank:v1", QUERY)
    intact = json.dumps(
        {
            "k": entry_key,
            "v": {
                "scores": {
                    alpha_key: provider.score(QUERY, "alpha"),
                    beta_key: provider.score(QUERY, "beta"),
                },
                "order": [alpha_key, beta_key],
            },
        },
        separators=(",", ":"),
    )
    torn = '{"k": "half-written", "v": {"scores": {"doc": 0.5'
    _cache(tmp_path).with_name("rerank.json.journal").write_text(
        json.dumps({"sidecar_version": 1}, separators=(",", ":"))
        + "\n"
        + intact
        + "\n"
        + torn,
        encoding="utf-8",
    )

    reloaded = RerankStore(str(_cache(tmp_path)))
    assert reloaded.stats()["size"] == 1, "the intact line replays, the torn one drops"
    assert reloaded.scores(provider, QUERY, ["alpha", "beta"]) == [
        {"index": 0, "score": provider.score(QUERY, "alpha")},
        {"index": 1, "score": provider.score(QUERY, "beta")},
    ]
    assert provider.calls == 0, "the intact journal line serves like a snapshot entry"
    # The torn line is counted, not dropped: a later append still works and the
    # damaged line folds away with the rest at compaction.
    added = reloaded.scores(_FakeProvider(), QUERY + "?", ["gamma"])
    assert added == [{"index": 0, "score": _FakeProvider.score(QUERY + "?", "gamma")}]

    # The torn line has no trailing newline, so the QUERY+? append landed on
    # the same line: the pair is one invalid line, dropped on load and folded
    # away at compaction -- the same torn-line rule the embedding journal has.
    # The swallowed entry is lost from disk (it stays served from memory in the
    # process that wrote it) and is re-scored on the next miss; nothing is ever
    # served stale.
    compact = RerankStore(str(_cache(tmp_path)))
    compact.compact_entries = 2
    assert compact.stats()["size"] == 1, "only the intact line replays"
    compact.scores(_FakeProvider(), QUERY + "??", ["delta"])
    assert not _journal(compact).exists(), "compaction folds the torn line away"
    folded = json.loads(_cache(tmp_path).read_text(encoding="utf-8"))
    assert len(folded["entries"]) == 2, "the snapshot holds the two surviving entries"

    replay = RerankStore(str(_cache(tmp_path)))
    fresh = _FakeProvider()
    assert replay.scores(fresh, QUERY, ["alpha", "beta"])[0]["score"] == provider.score(
        QUERY, "alpha"
    )
    assert replay.scores(fresh, QUERY + "??", ["delta"])[0]["score"] == _FakeProvider.score(
        QUERY + "??", "delta"
    )
    assert fresh.calls == 0, "the folded snapshot serves every surviving entry"
    assert replay.scores(fresh, QUERY + "?", ["gamma"])[0]["score"] == _FakeProvider.score(
        QUERY + "?", "gamma"
    )
    assert fresh.calls == 1, "the swallowed entry is re-scored, never served stale"


def test_interrupted_compaction_before_the_rename_keeps_every_entry(
    tmp_path, monkeypatch
):
    store = _journaled(tmp_path, compact_entries=4, journal_from=1)
    provider = _FakeProvider()
    store.scores(provider, QUERY, ["seed"])
    for i in range(3):
        store.scores(provider, f"query {i}", [f"doc {i}"])
    assert len(_journal_lines(store)) == 3, "still short of the pinned threshold"
    snapshot_before = store.cache_path.read_bytes()

    def _refuse(*args, **kwargs):
        raise OSError("simulated crash before the snapshot rename")

    monkeypatch.setattr(stores.os, "replace", _refuse)
    try:
        store.scores(provider, "query 3", ["doc 3"])
    finally:
        monkeypatch.setattr(stores.os, "replace", os.replace)

    assert store.cache_path.read_bytes() == snapshot_before, (
        "a compaction that cannot land must leave the previous snapshot valid"
    )
    assert len(_journal_lines(store)) == 4, "the journal still holds every append"
    assert sorted(p.name for p in tmp_path.iterdir()) == sorted(
        ["rerank.json", "rerank.json" + EMBED_CACHE_JOURNAL_SUFFIX]
    ), "no temporary file survives the interruption"

    reloaded = RerankStore(str(_cache(tmp_path)))
    fresh = _FakeProvider()
    assert reloaded.scores(fresh, QUERY, ["seed"]) is not None
    for i in range(4):
        assert reloaded.scores(fresh, f"query {i}", [f"doc {i}"]) is not None
    assert fresh.calls == 0, "nothing is re-scored after the interruption"


def test_interrupted_compaction_after_the_rename_replays_to_the_same_answer(
    tmp_path,
):
    """A journal left behind by a finished rename replays to identical values."""
    store = _journaled(tmp_path, compact_entries=2, journal_from=1)
    provider = _FakeProvider()
    store.scores(provider, QUERY, ["alpha"])
    store.scores(provider, QUERY + "?", ["beta"])
    surviving = _journal(store).read_text(encoding="utf-8")

    expected = store.scores(provider, QUERY + "?2", ["gamma"])
    assert not _journal(store).exists(), "the reference store really compacted"

    # The state a crash between the rename and the unlink leaves: a snapshot
    # that already holds the journal's entries, and the journal still on disk.
    _journal(store).write_text(surviving, encoding="utf-8")

    reloaded = RerankStore(str(_cache(tmp_path)))
    fresh = _FakeProvider()
    assert reloaded.scores(fresh, QUERY, ["alpha"]) is not None
    assert reloaded.scores(fresh, QUERY + "?", ["beta"]) is not None
    assert reloaded.scores(fresh, QUERY + "?2", ["gamma"]) == expected
    assert fresh.calls == 0


# --- PRESERVE: the behaviour the journal must not regress -------------------


def test_the_rerank_cache_still_writes_one_whole_file_and_no_journal_when_small(
    tmp_path,
):
    """The default store, below the journal threshold, is byte-for-byte as before."""
    provider = _FakeProvider()
    store = RerankStore(str(tmp_path / "rerank.json"))

    first = store.scores(provider, QUERY, ["a", "b"])
    second = store.scores(provider, QUERY, ["a", "b"])

    assert second == first
    assert store.stats() == {"hits": 1, "misses": 1, "size": 1}
    written = json.loads((tmp_path / "rerank.json").read_text(encoding="utf-8"))
    assert written["version"] == RERANK_CACHE_VERSION, "the versioned envelope is untouched"
    assert [p.name for p in tmp_path.iterdir()] == ["rerank.json"], (
        "a small cache writes no journal and no temporary file"
    )


def test_in_memory_mode_writes_no_file_at_all(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    store = RerankStore(cache_path=None)
    store.journal_from_entries = 0

    provider = _FakeProvider()
    first = store.scores(provider, QUERY, ["alpha"])
    second = store.scores(provider, QUERY, ["alpha"])

    assert second == first
    assert provider.calls == 1
    assert store.stats() == {"hits": 1, "misses": 1, "size": 1}
    assert list(tmp_path.iterdir()) == [], "an in-memory store writes nothing"


def test_a_corrupt_snapshot_beside_a_journal_is_still_a_working_cache(tmp_path):
    store = _journaled(tmp_path)
    provider = _FakeProvider()
    appended = store.scores(provider, QUERY + "?", ["gamma"])
    store.cache_path.write_text("{not json at all", encoding="utf-8")

    reloaded = RerankStore(str(_cache(tmp_path)))
    fresh = _FakeProvider()
    served = reloaded.scores(fresh, QUERY + "?", ["gamma"])
    assert served == appended, "the journal still applies over an unreadable snapshot"
    assert fresh.calls == 0
    assert reloaded.stats()["size"] == 1, "the unreadable snapshot contributes nothing"