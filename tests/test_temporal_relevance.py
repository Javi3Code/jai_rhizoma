"""T10 / P1-9: temporal relevance scoring through the public interface.

``MemoryFactors`` has always decayed with a 30-day half-life, but the candidate
dict never carried a usable timestamp, so ``boost`` returned ``1.0`` for every
item and the recency factor was a no-op on the real path. These tests pin the
repair at the level that was broken:

* ``EngramSource`` projects ``created_at`` and ``updated_at`` out of the store,
  defensively: a column the schema does not have is not invented, a NULL is not
  a date, and an unparseable value stays neutral instead of becoming "now".
* the projection travels under one ``_temporal``-prefixed key, and ``boost``
  consumes it (``updated_at`` first, ``created_at`` second) through the clock it
  already receives, so decay is a real number a test can pin.
* the prefixed view never reaches a returned result: the result-dict contract is
  unchanged, and with no metadata the output is exactly what it was before.

Nothing here reads ``~/.engram``: every database is a synthetic SQLite file
built inside ``tmp_path``.
"""

import os
import sqlite3
import sys
from datetime import datetime, timezone

sys.path.append(os.path.abspath("src"))

from memory import MemoryFactors  # noqa: E402
from providers import KeywordProvider, Provider  # noqa: E402
from smart_retrieval import SmartRetrieval  # noqa: E402
from sources import TEMPORAL_METADATA_PREFIX, EngramSource, TemporalFields  # noqa: E402
from stores import EmbeddingStore  # noqa: E402

NOW = 1_700_000_000.0
DAY = 24 * 3600.0

# The contract every result dict must carry. A temporal view that survived into
# a result would show up here as an extra key.
CONTRACT_KEYS = {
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
}


class FixedClock:
    """A clock the test owns: decay is pinned, and its use is countable."""

    def __init__(self, value: float = NOW):
        self.value = value
        self.calls = 0

    def __call__(self) -> float:
        self.calls += 1
        return self.value


def at(days_ago: float) -> float:
    """POSIX seconds for ``days_ago`` before the fixed instant."""
    return NOW - days_ago * DAY


def iso_at(days_ago: float) -> str:
    """The same instant in the ISO-8601 text form Engram stores."""
    moment = datetime.fromtimestamp(at(days_ago), tz=timezone.utc)
    return moment.strftime("%Y-%m-%dT%H:%M:%SZ")


def make_db(tmp_path, columns, rows):
    """Build a synthetic ``observations`` table and return its path.

    ``columns`` names the optional temporal columns the schema should carry:
    the real Engram schema is not ours, and ``updated_at`` may not exist at all.
    """
    path = tmp_path / "engram.db"
    conn = sqlite3.connect(str(path))
    try:
        column_sql = ["id INTEGER PRIMARY KEY", "title TEXT", "content TEXT"]
        for name in ("created_at", "updated_at"):
            if name in columns:
                column_sql.append(f"{name} TEXT")
        column_sql.append("deleted_at TEXT")
        conn.execute(f"CREATE TABLE observations ({', '.join(column_sql)})")

        names = ["id", "title", "content"] + [c for c in ("created_at", "updated_at")
                                             if c in columns]
        placeholders = ", ".join("?" for _ in names)
        for row in rows:
            conn.execute(
                f"INSERT INTO observations ({', '.join(names)}) VALUES ({placeholders})",
                [row.get(name) for name in names],
            )
        conn.commit()
    finally:
        conn.close()
    return str(path)


def two_memories():
    """Two memories with the same keyword text, 10 days and 400 days old."""
    return [
        {"id": 1, "title": "Servidor unico", "content": "servidor omlx unico",
         "created_at": iso_at(400)},
        {"id": 2, "title": "Servidor unico nuevo", "content": "servidor omlx unico",
         "created_at": iso_at(10)},
    ]


class FakeProvider(Provider):
    """In-process provider: no network, no key, constant scores.

    Constant embeddings and rerank scores mean the *only* thing that can move
    the ordering in these tests is the recency factor under test.
    """

    def embed(self, texts, *, role="document"):
        return [[1.0, 0.0] for _ in texts]

    def rerank(self, query, docs):
        return [{"index": i, "score": 0.5} for i in range(len(docs))]

    def is_available(self):
        return True

    def name(self):
        return "fake"


def build_retriever(clock, **kwargs):
    return SmartRetrieval(
        provider=FakeProvider(),
        store=EmbeddingStore(cache_path=None),
        memory_factors=MemoryFactors(half_life=30.0, clock=clock),
        rerank_depth=10,
        **kwargs,
    )


# --- the projection: what a candidate carries -------------------------------


def test_the_temporal_view_uses_one_prefixed_key():
    """One prefix owns the view, so the result assembly can drop it in one rule."""
    assert TEMPORAL_METADATA_PREFIX == "_temporal"


def test_candidates_projects_created_at_and_updated_at(tmp_path):
    """Both columns, when the schema has them, reach the candidate dict."""
    rows = [
        {"id": 1, "title": "Memoria", "content": "servidor omlx",
         "created_at": iso_at(400), "updated_at": iso_at(2)},
    ]
    db = make_db(tmp_path, ("created_at", "updated_at"), rows)

    candidates = EngramSource(db_path=db).candidates("servidor", top_k=5)

    assert len(candidates) == 1
    view = candidates[0][TEMPORAL_METADATA_PREFIX]
    assert isinstance(view, TemporalFields)
    assert view.created_at == iso_at(400)
    assert view.updated_at == iso_at(2)
    # updated_at wins: an edited memory is as fresh as its last edit.
    assert view.effective() == iso_at(2)


def test_get_keeps_its_pinned_three_key_contract(tmp_path):
    """The single-row read is deliberately not projected.

    Its dict is exactly ``{id, title, content}`` — pinned by
    ``tests/test_find_related.py`` — and ``find_related`` resolves neighbours
    from content alone, so the recency view belongs to the candidate read, the
    one that feeds a ranking.
    """
    rows = [{"id": 7, "title": "Memoria", "content": "servidor omlx",
             "created_at": iso_at(30), "updated_at": iso_at(1)}]
    db = make_db(tmp_path, ("created_at", "updated_at"), rows)

    row = EngramSource(db_path=db).get(7)

    assert row == {"id": 7, "title": "Memoria", "content": "servidor omlx"}


def test_a_schema_without_updated_at_degrades_to_created_at(tmp_path):
    """The column the store does not have is None, never a copy of another value."""
    db = make_db(tmp_path, ("created_at",), two_memories())

    candidates = EngramSource(db_path=db).candidates("servidor omlx", top_k=5)

    assert candidates, "the read must still return the rows"
    for candidate in candidates:
        view = candidate[TEMPORAL_METADATA_PREFIX]
        assert view.updated_at is None
        assert view.effective() == view.created_at
        assert view.created_at is not None


def test_a_schema_without_created_at_is_the_recorded_failure_it_was(tmp_path):
    """``created_at`` is not optional: its absence is diagnosable schema drift.

    The candidate read has always ordered by that documented column and the tool
    path reports its absence as ``engram_read_failed``; this unit makes only
    ``updated_at`` optional, so nothing here hides that drift. With no candidate
    to carry metadata the recency factor is neutral by construction.
    """
    db = make_db(tmp_path, (), [
        {"id": 1, "title": "Memoria", "content": "servidor omlx unico"},
    ])
    source = EngramSource(db_path=db)

    assert source.candidates("servidor omlx", top_k=5) == []
    assert source.last_error is not None
    assert source.last_error.startswith("engram_read_failed:")


def test_a_null_created_at_is_not_a_date(tmp_path):
    """NULL stays absent: it must not be read as the epoch, and is neutral."""
    db = make_db(tmp_path, ("created_at", "updated_at"), [
        {"id": 1, "title": "Memoria", "content": "servidor omlx",
         "created_at": None, "updated_at": None},
    ])

    candidate = EngramSource(db_path=db).candidates("servidor", top_k=5)[0]
    view = candidate[TEMPORAL_METADATA_PREFIX]

    assert view.created_at is None
    assert view.updated_at is None
    assert view.effective() is None
    assert MemoryFactors(half_life=30.0, clock=FixedClock()).boost(candidate) == 1.0


def test_an_unparseable_timestamp_is_neutral(tmp_path):
    """Garbage metadata cannot turn into "now" and must not raise."""
    db = make_db(tmp_path, ("created_at", "updated_at"), [
        {"id": 1, "title": "Memoria", "content": "servidor omlx",
         "created_at": "not a date", "updated_at": ""},
    ])

    candidate = EngramSource(db_path=db).candidates("servidor", top_k=5)[0]

    assert MemoryFactors(half_life=30.0, clock=FixedClock()).boost(candidate) == 1.0


# --- the factor: what the projection buys -----------------------------------


def test_boost_decays_from_the_projection_with_a_fixed_clock():
    """30 days old is worth 0.5 — the documented half-life, now reachable."""
    mf = MemoryFactors(half_life=30.0, clock=FixedClock())

    boost = mf.boost({TEMPORAL_METADATA_PREFIX: TemporalFields(created_at=iso_at(30))})

    assert abs(boost - 0.5) < 1e-9, boost


def test_updated_at_takes_precedence_over_created_at():
    """An edited memory decays from its edit, not from its creation."""
    mf = MemoryFactors(half_life=30.0, clock=FixedClock())

    view = TemporalFields(created_at=iso_at(400), updated_at=iso_at(2))
    boost = mf.boost({TEMPORAL_METADATA_PREFIX: view})

    assert abs(boost - 0.5 ** (2 / 30.0)) < 1e-9, boost
    # The value created_at alone would have produced is not what came back.
    assert boost > 0.5 ** (400 / 30.0)


def test_no_temporal_metadata_is_exactly_neutral():
    """The pre-T10 numbers: nothing to decay against means factor 1.0."""
    clock = FixedClock()
    mf = MemoryFactors(half_life=30.0, trust_weight=1.0, clock=clock)

    for item in (
        {},
        {"id": 3},
        {TEMPORAL_METADATA_PREFIX: TemporalFields()},
        {TEMPORAL_METADATA_PREFIX: TemporalFields(created_at=None, updated_at=None)},
        {"timestamp": None},
        {"timestamp": 0},
    ):
        assert mf.boost(item) == 1.0, item


def test_the_legacy_timestamp_still_drives_the_factor():
    """Existing callers pass a bare ``timestamp``; that keeps working."""
    mf = MemoryFactors(half_life=30.0, clock=FixedClock())

    assert abs(mf.boost({"timestamp": at(30)}) - 0.5) < 1e-9
    # An empty projection falls back to the legacy key instead of going neutral.
    assert abs(
        mf.boost({TEMPORAL_METADATA_PREFIX: TemporalFields(), "timestamp": at(30)}) - 0.5
    ) < 1e-9


# --- through smart_search: ordering and the unchanged result contract -------


def test_smart_search_prefers_the_newer_memory_and_strips_the_view(tmp_path):
    """Same base scores: only the projection can order these two, and it does."""
    db = make_db(tmp_path, ("created_at",), two_memories())
    clock = FixedClock()
    retriever = build_retriever(clock)
    candidates = EngramSource(db_path=db).candidates("servidor omlx", top_k=5)

    results = retriever.smart_search("servidor omlx", keyword_results=candidates, top_k=2)

    assert [r["id"] for r in results] == [2, 1], [r["id"] for r in results]
    assert results[0]["hybrid_score"] > results[1]["hybrid_score"]
    assert clock.calls == 1, f"one instant per search, saw {clock.calls}"
    for result in results:
        assert set(result) == CONTRACT_KEYS, set(result) - CONTRACT_KEYS
        assert not any(key.startswith(TEMPORAL_METADATA_PREFIX) for key in result)


def test_smart_search_order_is_monotonic_in_age(tmp_path):
    """Older means strictly smaller, for equal keyword/semantic/rerank input."""
    rows = [
        {"id": i, "title": f"Memoria {i}", "content": "servidor omlx unico",
         "created_at": iso_at(days)}
        for i, days in enumerate((0, 30, 60, 365))
    ]
    db = make_db(tmp_path, ("created_at",), rows)
    retriever = build_retriever(FixedClock())

    candidates = EngramSource(db_path=db).candidates("servidor omlx", top_k=10)
    results = retriever.smart_search("servidor omlx", keyword_results=candidates, top_k=10)

    by_id = {r["id"]: r["hybrid_score"] for r in results}
    assert [by_id[i] for i in range(4)] == sorted(by_id.values(), reverse=True)


def test_smart_search_with_a_single_created_at_keeps_the_previous_order(tmp_path):
    """Only created_at exists: ordering is the decayed keyword ranking, no new keys.

    A store written before ``updated_at`` existed still decays instead of losing
    the factor, and the result dict gains nothing.
    """
    rows = [
        {"id": 1, "title": "uno servidor", "content": "servidor omlx unico",
         "created_at": iso_at(2)},
        {"id": 2, "title": "otro", "content": "servidor omlx unico",
         "created_at": iso_at(400)},
    ]
    db = make_db(tmp_path, ("created_at",), rows)
    retriever = build_retriever(FixedClock())

    candidates = EngramSource(db_path=db).candidates("servidor omlx", top_k=5)
    results = retriever.smart_search("servidor omlx", keyword_results=candidates, top_k=5)

    assert [r["id"] for r in results] == [1, 2]
    assert all(set(r) == CONTRACT_KEYS for r in results)


def test_the_keyword_path_never_leaks_the_temporal_view():
    """The fallback has no fusion stage but must still keep the contract."""
    candidates = [
        {"id": 1, "title": "uno", "content": "servidor", "keyword_score": 2.0,
         TEMPORAL_METADATA_PREFIX: TemporalFields(created_at=iso_at(400))},
        {"id": 2, "title": "dos", "content": "otro servidor", "keyword_score": 1.0,
         TEMPORAL_METADATA_PREFIX: TemporalFields(created_at=iso_at(1))},
    ]
    retriever = SmartRetrieval(provider=KeywordProvider(), store=EmbeddingStore(cache_path=None))

    results = retriever.smart_search("servidor", keyword_results=candidates, top_k=5)

    assert [r["id"] for r in results] == [1, 2]
    for result in results:
        assert set(result) == CONTRACT_KEYS, set(result) - CONTRACT_KEYS
    assert results[0]["hybrid_score"] == 2.0


def test_an_empty_pool_stays_empty(tmp_path):
    """A read with no matches is still [] and carries no invented metadata."""
    db = make_db(tmp_path, ("created_at", "updated_at"), [])

    assert EngramSource(db_path=db).candidates("nada", top_k=5) == []
