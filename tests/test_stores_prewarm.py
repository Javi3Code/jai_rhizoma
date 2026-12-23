"""Explicit embedding-cache prewarm: pay the cold cost ahead of queries.

Motivation (odd/tasks/ontological-perf.md, T3 / S1): a cold embedding cache
costs 6.6-18.9 s of find_related latency on the first query of a new process
(tools/mcp/rhizoma_mcp.py:19-23). ``EmbeddingStore.prewarm`` evaluates the
existing ``vectors()`` content-hash/batch/persist path earlier, so the cost is
paid ahead of queries. The cache is a pure function of content, so prewarm adds
no state and changes no default behaviour: nothing calls it unless a caller
does.

Every test here drives the store through its public interface -- ``prewarm()``,
``vectors()``, ``stats()`` -- and inspects only the files the store documents.
Cache paths are ``tmp_path``, so nothing reads or writes the real
``~/.engram/`` state directory. The provider doubles are stdlib-only and
deterministic: no network, no dependencies.
"""

import ast
import hashlib
import json
import os
import sys

import pytest

sys.path.append(os.path.abspath("src"))

import stores  # noqa: E402
from stores import EMBED_SIDECAR_VERSION_KEY, EmbeddingStore  # noqa: E402


class FakeProvider:
    """Deterministic local double: one vector per text, no network at all."""

    def __init__(self, name="fake", fail_times=0):
        self._name = name
        self.fail_times = fail_times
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
        if self.fail_times > 0:
            self.fail_times -= 1
            raise RuntimeError("embed endpoint down")
        self.texts.extend(texts)
        return [
            [float(len(text)), float(sum(map(ord, text)) % 97)]
            for text in texts
        ]


TEXTS = [
    "the root network remembers",
    "a context retrieval package for agents",
    "content-addressed caches never go stale",
    "prewarm pays the cold cost ahead of queries",
]


def _expected_key(provider, text):
    """The content-hash key the store's lazy path computes for *text*."""
    return hashlib.sha256(f"{provider.fingerprint()}:{text}".encode("utf-8")).hexdigest()


def test_prewarm_fills_cache_and_serves_later_vectors(tmp_path):
    """prewarm() pays the embed once; the next vectors() call is served from cache."""
    cache_path = tmp_path / "embeddings.json"
    store = EmbeddingStore(str(cache_path))
    provider = FakeProvider()

    paid = store.prewarm(provider, TEXTS)

    assert paid == len(TEXTS)
    assert provider.embed_calls == 1
    assert provider.texts == TEXTS
    stats = store.stats()
    assert stats["size"] == len(TEXTS)
    assert stats["misses"] == len(TEXTS)
    assert stats["hits"] == 0

    # The snapshot on disk holds exactly the content-hash keys of the texts,
    # plus the additive version stamp.
    on_disk = json.loads(cache_path.read_text(encoding="utf-8"))
    assert on_disk[EMBED_SIDECAR_VERSION_KEY] == 1, "the snapshot carries the stamp"
    assert set(on_disk) - {EMBED_SIDECAR_VERSION_KEY} == {
        _expected_key(provider, t) for t in TEXTS
    }

    # A later query over the same texts pays nothing: same vectors, no embed.
    vectors = store.vectors(provider, TEXTS)
    assert provider.embed_calls == 1
    stats = store.stats()
    assert stats["hits"] == len(TEXTS)
    assert stats["misses"] == len(TEXTS)
    assert vectors == [on_disk[_expected_key(provider, t)] for t in TEXTS]


def test_second_prewarm_is_a_noop_hit(tmp_path):
    """A second prewarm() over the same texts is pure cache hits: no embed, no new state."""
    store = EmbeddingStore(str(tmp_path / "embeddings.json"))
    provider = FakeProvider()

    store.prewarm(provider, TEXTS)
    misses_after_first = store.stats()["misses"]
    store.prewarm(provider, TEXTS)

    assert provider.embed_calls == 1
    stats = store.stats()
    assert stats["misses"] == misses_after_first
    assert stats["hits"] == len(TEXTS)
    assert stats["size"] == len(TEXTS)


def test_prewarm_keys_match_the_lazy_path(tmp_path):
    """The keys prewarm writes are byte-identical to the keys vectors() would write."""
    prewarmed = EmbeddingStore(str(tmp_path / "prewarmed.json"))
    lazy = EmbeddingStore(str(tmp_path / "lazy.json"))
    provider = FakeProvider()

    prewarmed.prewarm(provider, TEXTS)
    lazy_vectors = lazy.vectors(provider, TEXTS)

    assert set(prewarmed._cache) == set(lazy._cache)
    prewarmed_file = json.loads(
        (tmp_path / "prewarmed.json").read_text(encoding="utf-8")
    )
    lazy_file = json.loads((tmp_path / "lazy.json").read_text(encoding="utf-8"))
    assert prewarmed_file == lazy_file
    # And the vectors served later are the very vectors prewarm paid for.
    assert prewarmed.vectors(provider, TEXTS) == lazy_vectors


def test_failing_embed_leaves_cache_unfilled(tmp_path):
    """A failed embed call poisons nothing: the cache stays empty and the file is never written."""
    cache_path = tmp_path / "embeddings.json"
    store = EmbeddingStore(str(cache_path))
    provider = FakeProvider(fail_times=1)

    with pytest.raises(RuntimeError):
        store.prewarm(provider, TEXTS)

    assert store.stats()["size"] == 0
    assert not cache_path.exists()
    assert store.journal_path is not None and not store.journal_path.exists()

    # The next lazy call pays the embed itself and fills the cache normally.
    vectors = store.vectors(provider, TEXTS)
    assert provider.embed_calls == 2
    assert store.stats()["size"] == len(TEXTS)
    assert len(vectors) == len(TEXTS)


def test_prewarm_empty_texts_never_calls_embed(tmp_path):
    """The empty batch is a boundary: no provider call, no state, no error."""
    store = EmbeddingStore(str(tmp_path / "embeddings.json"))
    provider = FakeProvider()

    assert store.prewarm(provider, []) == 0
    assert provider.embed_calls == 0
    assert store.stats() == {"hits": 0, "misses": 0, "size": 0}


def test_prewarm_path_adds_no_dependencies():
    """The bench slice is stdlib-only: prewarm ships with zero new dependencies."""
    bench_path = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "bench",
        "prewarm_bench.py",
    )
    with open(bench_path, "r", encoding="utf-8") as f:
        tree = ast.parse(f.read(), filename=bench_path)

    stdlib = set(sys.stdlib_module_names)
    local = {"stores"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                assert root in stdlib or root in local, f"non-stdlib import: {alias.name}"
        elif isinstance(node, ast.ImportFrom):
            if node.level == 0 and node.module:
                root = node.module.split(".")[0]
                assert root in stdlib or root in local, f"non-stdlib import: {node.module}"