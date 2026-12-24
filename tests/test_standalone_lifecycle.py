"""Offline e2e: the full standalone LocalStore lifecycle (audit S5 / T5).

Spec: ``odd/tasks/audit-backlog-impl.md`` S5 (B2c) -- one committed offline
end-to-end test of the standalone cycle with the local adapter: write ->
search -> backup -> restore -> verify, workspace-local (``tmp_path``), no
network, no API key, no Engram. The real modules, not mocks:

* ``local_store.LocalStore`` is the store, at an explicit ``tmp_path``;
* the opt-in registration pattern of ``memory_stack.register_adapter("local",
  store)`` puts it in the shipped registry, and ``resolve_adapter("local")``
  hands it back -- the corpus for the search path is read through the
  resolved adapter, so the registration is load-bearing, not decorative;
* the retrieval path the repo's tests use -- ``SmartRetrieval`` with the
  offline ``KeywordProvider`` and an in-memory ``EmbeddingStore``
  (``tests/test_keyword_index_integration.py``'s construction) -- ranks the
  written data: the record whose text overlaps the query leads the results;
* ``backup`` produces a real file that is itself a readable store;
* ``restore`` into a fresh store path round-trips every observation, every
  vector (exact to float32) and every metadata mapping faithfully;
* ``verify`` passes on the restored store;
* a refused restore -- a backup file at an unknown ``PRAGMA user_version`` --
  raises loudly and leaves the target store byte-identical, row count and
  readable contents untouched.

No test here touches the network, an API key, ``~/.engram`` or any path
outside ``tmp_path``.
"""

import os
import sqlite3
import sys

import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(REPO, "src")
BENCH = os.path.join(REPO, "bench")
for _path in (SRC, BENCH):
    if _path not in sys.path:
        sys.path.insert(0, _path)

import rhizoma.memory.memory_stack as memory_stack  # noqa: E402
from local_store import SCHEMA_VERSION, LocalStore  # noqa: E402
from memory_stack import (  # noqa: E402
    Observation,
    register_adapter,
    resolve_adapter,
)
from providers import KeywordProvider  # noqa: E402
from rhizoma_core import SmartRetrieval  # noqa: E402
from run_benchmark import build_candidates  # noqa: E402
from stores import EmbeddingStore  # noqa: E402


# --- fixtures and helpers --------------------------------------------------


class FakeClock:
    """A pinned clock: any zero-argument callable returning POSIX seconds."""

    def __init__(self, start: float = 1000.0):
        self.now = start

    def __call__(self) -> float:
        return self.now


# The three written records: a mapping with a vector and provenance extras,
# a second mapping with a shorter vector, and a plain Observation (no vector,
# canonical-empty metadata). The vectors are exact in float32 so the
# round-trip assertion can pin the values, not just their equality.
RATE_LIMIT = {
    "id": "rate-limit",
    "title": "Rate limiting",
    "content": "token bucket rate limit policy for the api gateway",
    "source": "e2e",
    "tags": ["policy", "api"],
    "salience": 0.8,
    "vector": [0.25, 0.5, -0.75],
    "owner": "jai",
    "revision": 3,
}
EMBEDDINGS = {
    "id": "embeddings",
    "title": "Embedding cache",
    "content": "the cache stores vectors beside the database",
    "source": "e2e",
    "tags": ["cache"],
    "vector": [0.1, -0.2],
    "owner": "jai",
}
PLAIN = Observation(
    id="plain",
    title="Plain observation",
    content="an observation without a vector rides the same store",
    source="e2e",
    tags=("note",),
    valid_from="2026-12-19T00:00:00+00:00",
    salience=0.5,
    valence=-0.25,
)
KEYS = ("rate-limit", "embeddings", "plain")
QUERY = "rate limit token bucket"


def _corpus(adapter) -> list:
    """The candidate corpus, read through the adapter's port ``read``."""
    corpus = []
    for key in KEYS:
        (obs,) = adapter.read(key)
        corpus.append({"id": obs.id, "title": obs.title, "content": obs.content})
    return corpus


def _offline_retriever() -> SmartRetrieval:
    """The offline keyword path, exactly as the repo's tests build it."""
    return SmartRetrieval(
        provider=KeywordProvider(),
        store=EmbeddingStore(cache_path=None),
    )


def _search(adapter) -> list:
    """One keyword-path search over the adapter's stored records."""
    pool = build_candidates(_corpus(adapter), QUERY)
    return _offline_retriever().smart_search(QUERY, keyword_results=pool, top_k=3)


# --- the lifecycle ----------------------------------------------------------


def test_standalone_local_store_full_lifecycle(tmp_path, monkeypatch):
    # An isolated registry: the opt-in pin must not leak "local" into other
    # suites' registry expectations (the pattern test_local_store.py pins).
    monkeypatch.setattr(memory_stack, "ADAPTERS", {})

    # -- write: the store is created on the first non-empty write ------------
    store_path = tmp_path / "store.sqlite3"
    store = LocalStore(store_path, clock=FakeClock())
    assert not store_path.exists()  # construction created nothing
    assert register_adapter("local", store) is None
    resolved = resolve_adapter("local")
    assert resolved is store

    assert store.write([RATE_LIMIT, EMBEDDINGS, PLAIN]) == 3
    assert store_path.is_file()
    assert store.stats().rows == 3

    # -- search: the written data is retrievable through the search path ----
    results = _search(resolved)
    assert [row["id"] for row in results][0] == "rate-limit"
    assert {row["id"] for row in results} == set(KEYS)

    # -- backup: a real file, itself a readable store, source untouched -----
    backup_path = tmp_path / "backup.sqlite3"
    returned = store.backup(backup_path)
    assert returned == backup_path
    assert backup_path.is_file()
    assert LocalStore(backup_path).stats().rows == 3
    assert store.stats().rows == 3  # the backup never mutated the source

    # -- restore: a fresh store path round-trips faithfully ------------------
    restored_path = tmp_path / "restored.sqlite3"
    fresh = LocalStore(restored_path)
    report = fresh.restore(backup_path)
    assert report.path == str(restored_path)
    assert report.rows == 3
    assert report.schema_version == SCHEMA_VERSION

    for key in KEYS:
        # Observations, vectors (exact to float32) and metadata all round-trip.
        assert fresh.read(key) == store.read(key)
        assert fresh.vector(key) == store.vector(key)
        assert fresh.metadata(key) == store.metadata(key)
    assert fresh.vector("rate-limit") == (0.25, 0.5, -0.75)
    assert fresh.metadata("rate-limit") == {"owner": "jai", "revision": 3}
    assert fresh.vector("plain") is None
    assert fresh.metadata("plain") == {}

    # The restored data is still retrievable through the search path, with
    # exactly the ranking the pre-backup store produced.
    assert _search(fresh) == results

    # -- verify: the restored store passes ----------------------------------
    verify = fresh.verify()
    assert verify.valid is True
    assert verify.integrity == "ok"
    assert verify.rows == 3
    assert verify.errors == ()

    # -- refused restore: an unknown version refuses loudly, target untouched
    fake_backup = tmp_path / "fake_backup.sqlite3"
    conn = sqlite3.connect(fake_backup)
    conn.execute("PRAGMA user_version=999")
    conn.execute("CREATE TABLE observations (key TEXT PRIMARY KEY NOT NULL)")
    conn.execute("INSERT INTO observations (key) VALUES ('ghost')")
    conn.commit()
    conn.close()

    target = LocalStore(restored_path)
    before_bytes = restored_path.read_bytes()
    before_rows = target.stats().rows
    with pytest.raises(
        ValueError, match=r"unsupported version 999; this build reads version 1"
    ):
        target.restore(fake_backup)
    # The refusal wrote nothing: the target store is byte-identical, its row
    # count unchanged, and its restored contents still readable.
    assert restored_path.read_bytes() == before_bytes
    assert target.stats().rows == before_rows
    assert target.read("rate-limit") == store.read("rate-limit")