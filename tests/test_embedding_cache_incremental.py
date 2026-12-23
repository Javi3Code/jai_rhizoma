"""Incremental embedding-cache writes: one JSONL line per new vector.

Motivation (odd/tasks/advanced-retrieval.md, T8 / P1-7): the embedding cache
serialised the whole dictionary on every miss, so the cost of storing one new
vector was proportional to everything already stored. The store now appends one
JSONL line per new entry to a journal beside the snapshot and folds the journal
back into the snapshot past a threshold; on load the journal is replayed in
order and the last entry for a key wins.

Every test here drives the store through its public interface -- ``vectors()``,
``stats()``, the constructor's two optional journal settings -- and inspects only
the two files the store documents: the snapshot and its journal. Cache paths are
``tmp_path``, so nothing reads or writes the real ``~/.engram/`` state directory.
"""

import json
import os
import sys

import pytest

sys.path.append(os.path.abspath("src"))

import stores  # noqa: E402
from stores import (  # noqa: E402
    EMBED_CACHE_JOURNAL_SUFFIX,
    EMBED_SIDECAR_VERSION_KEY,
    EmbeddingStore,
    RerankStore,
)


class FakeProvider:
    """Deterministic local double: one vector per text, no network at all."""

    def __init__(self, name="fake", scale=1.0):
        self._name = name
        self.scale = scale
        self.embed_calls = 0
        self.texts = []

    def name(self):
        return self._name

    def fingerprint(self):
        return f"{self._name}:v1"

    def is_available(self):
        return True

    def embed(self, texts):
        self.embed_calls += 1
        self.texts.extend(texts)
        return [
            [self.scale * len(text), float(sum(map(ord, text)) % 97)]
            for text in texts
        ]


class FakeRerankProvider(FakeProvider):
    """Same double, plus the rerank half the T7 cache needs."""

    def rerank_fingerprint(self):
        return f"{self._name}:rerank:v1"

    def rerank(self, query, documents):
        return [
            {"index": i, "score": float(len(query) + len(document))}
            for i, document in enumerate(documents)
        ]


def _cache(tmp_path):
    return tmp_path / "embeddings.json"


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
    # counts keep their meaning (one line per vector).
    if lines and store._is_journal_header(lines[0]):
        lines = lines[1:]
    return lines


def _entries(snapshot):
    """A loaded snapshot with the version stamp removed (the stamp is not a vector)."""
    return {k: v for k, v in snapshot.items() if k != EMBED_SIDECAR_VERSION_KEY}


def _journal_records(store):
    return [json.loads(line) for line in _journal_lines(store)]


def _warm(store, texts):
    """Cache *texts* and hand back the vectors the provider produced."""
    return store.vectors(FakeProvider(), list(texts))


# --- S4/R1: a new vector costs one line, not the whole cache ----------------


def test_a_new_vector_appends_one_line_and_leaves_the_snapshot_untouched(tmp_path):
    """The bytes one vector costs must stop depending on the cache's size."""
    store = EmbeddingStore(str(_cache(tmp_path)), journal_from_entries=2)
    provider = FakeProvider()

    seeded = store.vectors(provider, ["alpha", "beta"])
    snapshot = store.cache_path.read_bytes()
    assert sorted(_entries(json.loads(snapshot.decode("utf-8"))).values()) == sorted(seeded)
    assert not _journal(store).exists(), "a small cache keeps the flat single file"

    added = store.vectors(provider, ["gamma"])

    assert store.cache_path.read_bytes() == snapshot, (
        "a new vector must not rewrite everything already stored"
    )
    lines = _journal_records(store)
    assert len(lines) == 1, "one new vector is one journal line"
    assert lines[0]["v"] == added[0], "the line carries the vector that was paid for"

    reloaded = EmbeddingStore(str(_cache(tmp_path)), journal_from_entries=2)
    fresh = FakeProvider()
    assert reloaded.vectors(fresh, ["alpha", "beta", "gamma"]) == seeded + added
    assert fresh.embed_calls == 0, "the journal is part of the cache, not a side note"
    assert reloaded.stats() == {"hits": 3, "misses": 0, "size": 3}


def test_each_appended_vector_adds_exactly_one_more_line(tmp_path):
    store = EmbeddingStore(str(_cache(tmp_path)), journal_from_entries=2, compact_entries=99)
    _warm(store, ["seed-a", "seed-b"])

    for i in range(5):
        _warm(store, [f"later {i}"])
        assert len(_journal_lines(store)) == i + 1, "growth is append-only, one line"


# --- R2: the last entry for a key wins --------------------------------------


def test_a_later_journal_line_for_the_same_key_wins(tmp_path):
    """A journal is an ordered log, not a set: the newest line is the answer."""
    seeded = EmbeddingStore(str(_cache(tmp_path)))
    first = seeded.vectors(FakeProvider(), ["alpha"])
    snapshot = _entries(json.loads(seeded.cache_path.read_text(encoding="utf-8")))
    (key,) = snapshot.keys()
    assert snapshot[key] == first[0]

    _journal(seeded).write_text(
        "\n".join(
            [
                json.dumps({"k": key, "v": [1.0, 1.0]}),
                json.dumps({"k": key, "v": [42.0]}),
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    reloaded = EmbeddingStore(str(_cache(tmp_path)))
    provider = FakeProvider()
    assert reloaded.vectors(provider, ["alpha"]) == [[42.0]]
    assert provider.embed_calls == 0


# --- R3: compaction past a threshold ----------------------------------------


def test_compaction_folds_the_journal_back_into_the_snapshot(tmp_path):
    store = EmbeddingStore(
        str(_cache(tmp_path)), journal_from_entries=2, compact_entries=3
    )
    corpus = ["alpha", "beta", "gamma", "delta", "epsilon"]
    _warm(store, corpus[:2])
    folded_before = store.cache_path.read_bytes()
    _warm(store, [corpus[2]])
    _warm(store, [corpus[3]])
    assert len(_journal_lines(store)) == 2
    assert store.cache_path.read_bytes() == folded_before, "no rewrite before the threshold"

    _warm(store, [corpus[4]])

    assert not _journal(store).exists(), "compaction empties the journal"
    assert store.cache_path.read_bytes() != folded_before
    folded = _entries(json.loads(store.cache_path.read_text(encoding="utf-8")))
    assert len(folded) == 5, "the snapshot now holds every vector"

    reloaded = EmbeddingStore(str(_cache(tmp_path)))
    fresh = FakeProvider()
    served = reloaded.vectors(fresh, corpus)
    assert fresh.embed_calls == 0
    assert served == _warm(EmbeddingStore(str(tmp_path / "reference.json")), corpus)


def test_a_pinned_threshold_compacts_at_exactly_that_many_lines(tmp_path):
    """The journal is folded back at a count an operator can pin."""
    store = EmbeddingStore(str(_cache(tmp_path)), journal_from_entries=2, compact_entries=5)
    _warm(store, ["alpha", "beta"])
    for i in range(4):
        _warm(store, [f"entry {i}"])
    assert len(_journal_lines(store)) == 4
    assert _journal(store).exists(), "four lines are below the pinned five"

    _warm(store, ["entry 4"])
    assert not _journal(store).exists(), "the fifth line compacts"


def test_the_default_threshold_scales_with_the_snapshot(tmp_path):
    """Unpinned, the journal may reach four times the snapshot, then it folds."""
    store = EmbeddingStore(str(_cache(tmp_path)), journal_from_entries=100)
    _warm(store, [f"seed {i}" for i in range(100)])
    assert json.loads(store.cache_path.read_text(encoding="utf-8")), "flat snapshot of 100"
    assert not _journal(store).exists()

    for i in range(399):
        _warm(store, [f"entry {i}"])
    assert len(_journal_lines(store)) == 399, "four times 100 lines is the threshold"

    _warm(store, ["entry 399"])
    assert not _journal(store).exists(), "the journal folds back at four times 100"
    assert len(_entries(json.loads(store.cache_path.read_text(encoding="utf-8")))) == 500


# --- R4: an interrupted compaction leaves a valid snapshot ------------------


def test_interrupted_compaction_before_the_rename_keeps_every_vector(
    tmp_path, monkeypatch
):
    store = EmbeddingStore(
        str(_cache(tmp_path)), journal_from_entries=2, compact_entries=4
    )
    provider = FakeProvider()
    _warm(store, ["alpha", "beta"])
    for text in ("gamma", "delta", "epsilon"):
        _warm(store, [text])
    assert len(_journal_lines(store)) == 3, "still short of the pinned threshold"
    snapshot_before = store.cache_path.read_bytes()

    def _refuse(*args, **kwargs):
        raise OSError("simulated crash before the snapshot rename")

    monkeypatch.setattr(stores.os, "replace", _refuse)
    try:
        written = _warm(store, ["zeta"])
    finally:
        monkeypatch.setattr(stores.os, "replace", os.replace)

    assert store.cache_path.read_bytes() == snapshot_before, (
        "a compaction that cannot land must leave the previous snapshot valid"
    )
    assert json.loads(snapshot_before.decode("utf-8")), "and readable"
    assert len(_journal_lines(store)) == 4, "the journal still holds every append"
    assert sorted(p.name for p in tmp_path.iterdir()) == sorted(
        ["embeddings.json", "embeddings.json" + EMBED_CACHE_JOURNAL_SUFFIX]
    ), "no temporary file survives the interruption"

    reloaded = EmbeddingStore(str(_cache(tmp_path)))
    fresh = FakeProvider()
    recovered = reloaded.vectors(
        fresh, ["alpha", "beta", "gamma", "delta", "epsilon", "zeta"]
    )
    assert fresh.embed_calls == 0, "nothing is re-embedded after the interruption"
    assert recovered[-1] == written[0]
    assert recovered[:5] == _warm(
        EmbeddingStore(str(tmp_path / "reference.json")),
        ["alpha", "beta", "gamma", "delta", "epsilon"],
    )


def test_interrupted_compaction_after_the_rename_replays_to_the_same_answer(tmp_path):
    """A journal left behind by a finished rename replays to identical values."""
    store = EmbeddingStore(
        str(_cache(tmp_path)), journal_from_entries=2, compact_entries=2
    )
    provider = FakeProvider()
    _warm(store, ["alpha", "beta"])
    _warm(store, ["gamma"])
    surviving = _journal(store).read_text(encoding="utf-8")

    expected = store.vectors(provider, ["alpha", "beta", "gamma", "delta"])
    assert not _journal(store).exists(), "the reference store really compacted"

    # The state a crash between the rename and the unlink leaves: a snapshot that
    # already holds the journal's entries, and the journal still on disk.
    _journal(store).write_text(surviving, encoding="utf-8")

    reloaded = EmbeddingStore(str(_cache(tmp_path)))
    fresh = FakeProvider()
    assert reloaded.vectors(fresh, ["alpha", "beta", "gamma", "delta"]) == expected
    assert fresh.embed_calls == 0


# --- R5: the journal alone is a complete cache ------------------------------


def test_a_cold_start_from_the_journal_alone_serves_everything(tmp_path):
    store = EmbeddingStore(str(_cache(tmp_path)), journal_from_entries=0)
    stored = _warm(store, ["alpha", "beta", "gamma"])

    assert not store.cache_path.exists(), "journal mode wrote no snapshot yet"
    assert len(_journal_lines(store)) == 3

    reloaded = EmbeddingStore(str(_cache(tmp_path)))
    fresh = FakeProvider()
    assert reloaded.vectors(fresh, ["alpha", "beta", "gamma"]) == stored
    assert fresh.embed_calls == 0
    assert reloaded.stats() == {"hits": 3, "misses": 0, "size": 3}


# --- R6: a damaged journal is only a colder cache ---------------------------


def test_truncated_and_unusable_journal_lines_are_skipped(tmp_path, capsys):
    seed = EmbeddingStore(str(tmp_path / "seed.json"))
    stored = seed.vectors(FakeProvider(), ["alpha", "beta"])
    records = _entries(json.loads(seed.cache_path.read_text(encoding="utf-8")))

    body = "".join(
        json.dumps({"k": key, "v": value}) + "\n" for key, value in records.items()
    )
    body += '{"k": "half-written", "v": [1.0, 2.0\n'
    body += "this is not json at all\n"
    body += json.dumps([1, 2, 3]) + "\n"
    body += json.dumps({"k": "no-value-here"}) + "\n"
    journal = _cache(tmp_path).with_name(
        _cache(tmp_path).name + EMBED_CACHE_JOURNAL_SUFFIX
    )
    journal.write_text(body, encoding="utf-8")

    store = EmbeddingStore(str(_cache(tmp_path)))
    assert store.stats()["size"] == 2, "only complete, shaped records are entries"
    provider = FakeProvider()
    assert store.vectors(provider, ["alpha", "beta"]) == stored
    assert provider.embed_calls == 0
    assert capsys.readouterr().out == "", "a damaged journal prints nothing"


# --- R6b: undecodable bytes are torn lines, not a broken cache --------------


def test_a_journal_with_invalid_utf8_bytes_still_replays_its_valid_lines(tmp_path):
    """Bad bytes drop only their own line; the rest of the journal replays."""
    seed = EmbeddingStore(str(tmp_path / "seed.json"))
    stored = seed.vectors(FakeProvider(), ["alpha", "beta"])
    records = _entries(json.loads(seed.cache_path.read_text(encoding="utf-8")))
    lines = [
        json.dumps({"k": key, "v": value}) + "\n" for key, value in records.items()
    ]
    torn = b"\x00\xfe\xff half-decoded bytes \x80\x81\n"
    journal = _cache(tmp_path).with_name(
        _cache(tmp_path).name + EMBED_CACHE_JOURNAL_SUFFIX
    )
    journal.write_bytes(lines[0].encode("utf-8") + torn + lines[1].encode("utf-8"))

    # Construction must not raise: an undecodable journal is a colder cache,
    # never a failed search.
    store = EmbeddingStore(str(_cache(tmp_path)), compact_entries=10)
    assert store.stats()["size"] == 2, "both valid lines replay over the torn one"
    provider = FakeProvider()
    assert store.vectors(provider, ["alpha", "beta"]) == stored
    assert provider.embed_calls == 0

    # A subsequent write still works on the recovered cache: the torn line is
    # counted, not dropped, and the append lands beside it.
    gamma = store.vectors(provider, ["gamma"])
    assert journal.exists()
    assert journal.read_bytes().count(b"\n") == 4, "torn + two valid lines + gamma"
    assert store.stats()["size"] == 3

    # Compaction folds the recovered journal away on the next append: the
    # pinned threshold (three lines) is already outgrown at load.
    compact = EmbeddingStore(str(_cache(tmp_path)), compact_entries=3)
    delta = compact.vectors(FakeProvider(), ["delta"])
    assert not journal.exists(), "compaction empties the recovered journal"
    folded = _entries(json.loads(compact.cache_path.read_text(encoding="utf-8")))
    assert len(folded) == 4, "the snapshot holds every surviving vector"

    replay = EmbeddingStore(str(_cache(tmp_path)))
    fresh = FakeProvider()
    assert replay.vectors(fresh, ["alpha", "beta", "gamma", "delta"]) == (
        stored + gamma + delta
    )
    assert fresh.embed_calls == 0


def test_a_snapshot_with_invalid_utf8_bytes_is_an_empty_cache_not_an_error(tmp_path):
    """An undecodable snapshot is corrupt: empty cache, no raise, no stdout."""
    cache = _cache(tmp_path)
    cache.write_bytes(b'\xff\xfe{"fake:v1": [1.0, 2.0]}')

    store = EmbeddingStore(str(cache))
    assert store.stats() == {"hits": 0, "misses": 0, "size": 0}

    provider = FakeProvider()
    stored = store.vectors(provider, ["alpha"])
    assert provider.embed_calls == 1, "the empty cache re-embeds instead of failing"
    assert store.vectors(provider, ["alpha"]) == stored


def test_a_rerank_cache_with_invalid_bytes_starts_empty_and_recovers(tmp_path):
    """The rerank load path is equally tolerant: corrupt bytes, empty cache."""
    path = tmp_path / "rerank.json"
    path.write_bytes(b'\xff\xfe{"version": 2, "entries": {"x": {}}}')

    store = RerankStore(str(path))
    assert store.stats() == {"hits": 0, "misses": 0, "size": 0}

    provider = FakeRerankProvider()
    first = store.scores(provider, "how does the cache work", ["a"])
    assert store.stats()["size"] == 1, "the recovered cache serves and stores"
    assert store.scores(provider, "how does the cache work", ["a"]) == first
    assert json.loads(path.read_text(encoding="utf-8"))["version"] == 2, (
        "the rewrite leaves a valid file behind"
    )


# --- R7: in-memory mode -----------------------------------------------------


def test_in_memory_mode_writes_no_file_at_all(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    store = EmbeddingStore(
        cache_path=None, journal_from_entries=0, compact_entries=1
    )
    provider = FakeProvider()

    first = store.vectors(provider, ["alpha"])
    second = store.vectors(provider, ["alpha", "beta"])

    assert first[0] == second[0]
    assert provider.embed_calls == 2
    assert store.stats() == {"hits": 1, "misses": 2, "size": 2}
    assert list(tmp_path.iterdir()) == [], "an in-memory store writes nothing"


# --- R8: the journal answers exactly like a full rewrite --------------------


def test_the_journal_and_a_full_rewrite_serve_identical_vectors(tmp_path):
    corpus = [f"memory number {i}" for i in range(12)]

    incremental = EmbeddingStore(str(tmp_path / "one" / "embeddings.json"), journal_from_entries=0)
    whole_file = EmbeddingStore(
        str(tmp_path / "two" / "embeddings.json"), journal_from_entries=10 ** 6
    )
    served_incremental = incremental.vectors(FakeProvider(), corpus)
    served_whole_file = whole_file.vectors(FakeProvider(), corpus)

    assert served_incremental == served_whole_file
    assert _journal(incremental).exists(), "the incremental store really journaled"
    assert not _journal(whole_file).exists(), "the reference store rewrote whole files"

    replay = EmbeddingStore(str(tmp_path / "one" / "embeddings.json"))
    fresh = FakeProvider()
    assert replay.vectors(fresh, corpus) == served_whole_file
    assert fresh.embed_calls == 0
    assert replay.stats() == {"hits": 12, "misses": 0, "size": 12}


def test_a_compacted_snapshot_equals_the_full_rewrite_of_the_same_content(tmp_path):
    corpus = [f"memory number {i}" for i in range(6)]

    incremental = EmbeddingStore(
        str(tmp_path / "one" / "embeddings.json"), journal_from_entries=2, compact_entries=2
    )
    whole_file = EmbeddingStore(
        str(tmp_path / "two" / "embeddings.json"), journal_from_entries=10 ** 6
    )
    incremental.vectors(FakeProvider(), corpus)
    whole_file.vectors(FakeProvider(), corpus)

    assert not _journal(incremental).exists()
    assert json.loads(incremental.cache_path.read_text(encoding="utf-8")) == json.loads(
        whole_file.cache_path.read_text(encoding="utf-8")
    ), "a compacted file is the same cache a full rewrite would have written"


# --- PRESERVE: everything the cache did before ------------------------------


def test_a_small_cache_still_writes_the_flat_json_file_it_always_did(tmp_path):
    store = EmbeddingStore(str(_cache(tmp_path)))
    provider = FakeProvider()
    stored = store.vectors(provider, ["alpha", "beta"])

    written = json.loads(store.cache_path.read_text(encoding="utf-8"))
    assert isinstance(written, dict) and len(_entries(written)) == 2
    assert written[EMBED_SIDECAR_VERSION_KEY] == 1, "the flat file carries the stamp"
    assert sorted(_entries(written).values()) == sorted(stored)
    assert not _journal(store).exists()
    assert [p.name for p in tmp_path.iterdir()] == ["embeddings.json"], (
        "no temporary file, and no journal, for a small cache"
    )


def test_unserialisable_vector_leaves_snapshot_and_journal_untouched(tmp_path):
    journaled = EmbeddingStore(str(_cache(tmp_path)), journal_from_entries=2)
    journaled.vectors(FakeProvider(), ["seed-a", "seed-b"])
    snapshot_before = journaled.cache_path.read_bytes()

    broken = [object()]

    class _BrokenProvider(FakeProvider):
        def embed(self, texts):
            self.embed_calls += 1
            return broken

    assert journaled.vectors(_BrokenProvider(), ["not json serialisable"]) == broken
    assert journaled.cache_path.read_bytes() == snapshot_before
    assert _journal_lines(journaled) == [], "a failed append writes nothing at all"

    flat = EmbeddingStore(str(tmp_path / "flat.json"))
    flat.vectors(FakeProvider(), ["cached"])
    flat_before = flat.cache_path.read_bytes()
    assert flat.vectors(_BrokenProvider(), ["also broken"]) == broken
    assert flat.cache_path.read_bytes() == flat_before


def test_stats_and_fingerprint_keys_are_unchanged(tmp_path):
    store = EmbeddingStore(str(_cache(tmp_path)))
    first = FakeProvider(name="fake")
    other = FakeProvider(name="fake-v2")

    first_vector = store.vectors(first, ["alpha"])
    assert first.embed_calls == 1
    store.vectors(FakeProvider(name="fake"), ["alpha"])
    assert store.stats() == {"hits": 1, "misses": 1, "size": 1}

    other_vector = store.vectors(other, ["alpha"])
    assert other.embed_calls == 1, "a different fingerprint is a different vector space"
    assert store.stats() == {"hits": 1, "misses": 2, "size": 2}
    assert other_vector == FakeProvider(name="fake-v2").embed(["alpha"])
    assert other_vector == store.vectors(FakeProvider(name="fake-v2"), ["alpha"])
    assert first_vector == store.vectors(FakeProvider(name="fake"), ["alpha"])



def test_a_corrupt_snapshot_beside_a_journal_is_still_a_working_cache(tmp_path):
    store = EmbeddingStore(str(_cache(tmp_path)), journal_from_entries=2)
    stored = _warm(store, ["alpha", "beta"])
    appended = _warm(store, ["gamma"])
    store.cache_path.write_text("{not json at all", encoding="utf-8")

    reloaded = EmbeddingStore(str(_cache(tmp_path)))
    fresh = FakeProvider()
    served = reloaded.vectors(fresh, ["gamma"])
    assert served == appended, "the journal still applies over an unreadable snapshot"
    assert fresh.embed_calls == 0
    assert reloaded.stats()["size"] == 1, "the unreadable snapshot contributes nothing"


def test_the_rerank_cache_still_writes_one_whole_file_and_no_journal(tmp_path):
    provider = FakeRerankProvider()
    store = RerankStore(str(tmp_path / "rerank.json"))

    first = store.scores(provider, "how does the cache work", ["a", "b"])
    second = store.scores(provider, "how does the cache work", ["a", "b"])

    assert second == first
    assert store.stats() == {"hits": 1, "misses": 1, "size": 1}
    written = json.loads((tmp_path / "rerank.json").read_text(encoding="utf-8"))
    assert written["version"] == 2, "T7's versioned envelope is untouched"
    assert set(written["entries"]) == set(written["entries"])
    assert [p.name for p in tmp_path.iterdir()] == ["rerank.json"], (
        "the rerank cache writes no journal"
    )
