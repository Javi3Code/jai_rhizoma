"""Pluggable graph port with stdlib adapters (T6 / S2, S6).

The rules pinned here, and nothing else:

* one closed relation vocabulary (the seven §5.7 edge names) and one weight
  interval ``[0.0, 1.0]``; a bad edge is refused before anything is stored, so
  rejected input leaves the stored graph and its counters unchanged;
* ``neighbours`` is weighted, oriented outward from the asked node, deduplicated
  across reciprocal edges and deterministically ordered;
* ``traverse`` is multi-hop, cycle-safe, deterministic and always bounded by
  ``depth`` and ``budget``; the SQLite adapter answers it with a recursive CTE
  (``UNION``, not ``UNION ALL``) and the in-memory adapter answers the same
  question identically;
* the registry refuses a duplicate name without overwriting the shipped entry,
  and ``JAI_CTX_GRAPH_ADAPTER`` resolves through an injectable mapping where
  blank / ``off`` / ``-`` mean "no graph" and an unknown name raises loudly;
* ``read_only=True`` never creates a sidecar file and never writes to an
  existing one, and a corrupt or foreign database degrades without raising and
  without emptying a result set a fallback can serve;
* ``adapt_relations`` wraps any object (or callable) exposing ``relations`` by
  duck typing, with no import of ``src/memory_graph.py`` and no knowledge of its
  class;
* no graph-database driver, no query language strings, no service and no
  network: the registry has no adapter named ``neo4j`` and importing the module
  pulls no forbidden dependency into ``sys.modules``.
"""

import ast
import dataclasses
import os
import sqlite3
import subprocess
import sys
import tomllib
from pathlib import Path
from types import SimpleNamespace

import pytest

REPO = Path(__file__).resolve().parent.parent
SRC = str(REPO / "src")
if SRC not in sys.path:
    sys.path.insert(0, SRC)

import graph_ports  # noqa: E402
from graph_ports import (  # noqa: E402
    DEFAULT_MIN_WEIGHT,
    DEFAULT_WEIGHT,
    GRAPH_ADAPTERS,
    GRAPH_ADAPTER_ENV,
    RELATION_KINDS,
    GraphEdge,
    GraphPort,
    GraphReadOnlyError,
    InMemoryGraphAdapter,
    SqliteCTEAdapter,
    adapt_relations,
    configured_graph_adapter,
    register_graph_adapter,
    resolve_graph_adapter,
)

FORBIDDEN_MODULES = frozenset(
    {
        "neo4j",
        "networkx",
        "memory_graph",
        "engram",
        "gentle_engram",
        "openai",
        "requests",
        "httpx",
        "graphiti",
        "zep",
        "letta",
        "mem0",
    }
)


@pytest.fixture(autouse=True)
def _isolate_registry():
    """Every test starts from the shipped registry and never leaves changes."""
    snapshot = dict(GRAPH_ADAPTERS)
    try:
        yield
    finally:
        GRAPH_ADAPTERS.clear()
        GRAPH_ADAPTERS.update(snapshot)


def _shape(edges):
    """Each edge as a plain tuple, so equality checks read as the contract."""
    return [(edge.src_id, edge.dst_id, edge.kind, edge.weight) for edge in edges]


def _dsts(edges):
    return [edge.dst_id for edge in edges]


class _FakeAdapter:
    """Minimal duck-typed adapter: only the protocol's three members."""

    def __init__(self, name="fake"):
        self._name = name
        self.calls = []

    @property
    def name(self):
        return self._name

    def neighbours(self, node, *, min_weight=DEFAULT_MIN_WEIGHT):
        self.calls.append(("neighbours", node, min_weight))
        return ()

    def traverse(self, start, *, depth, budget, min_weight=DEFAULT_MIN_WEIGHT):
        self.calls.append(("traverse", start, depth, budget, min_weight))
        return ()


# ---------------------------------------------------------------------------
# Vocabulary, port shape and edge validation.
# ---------------------------------------------------------------------------


def test_relation_vocabulary_is_closed_and_the_port_has_the_pinned_shape():
    assert RELATION_KINDS == (
        "mentions",
        "about_person",
        "in_project",
        "precedes",
        "supersedes",
        "contradicts",
        "consolidated_into",
    )
    assert isinstance(RELATION_KINDS, tuple), "the vocabulary must be immutable"
    assert DEFAULT_WEIGHT == 0.5
    assert DEFAULT_MIN_WEIGHT == 0.5
    assert GRAPH_ADAPTER_ENV == "JAI_CTX_GRAPH_ADAPTER"

    for attr in ("name", "neighbours", "traverse"):
        assert hasattr(GraphPort, attr), f"GraphPort must declare {attr}"

    memory = InMemoryGraphAdapter()
    assert isinstance(memory, GraphPort)
    assert memory.name == "memory"
    sqlite_adapter = SqliteCTEAdapter()
    assert isinstance(sqlite_adapter, GraphPort)
    assert sqlite_adapter.name == "sqlite"
    sqlite_adapter.close()


def test_rejected_edges_leave_the_stored_graph_unchanged():
    memory = InMemoryGraphAdapter()
    with pytest.raises(ValueError) as bad_kind:
        memory.add(1, 2, "related_to")
    assert "related_to" in str(bad_kind.value)
    assert "mentions" in str(bad_kind.value), "the error must name the closed list"
    for weight in (1.5, -0.1):
        with pytest.raises(ValueError):
            memory.add(1, 2, "mentions", weight=weight)
    with pytest.raises(TypeError):
        memory.add(1, 2, "mentions", weight="heavy")
    with pytest.raises(ValueError):
        memory.add(1, 1, "precedes")
    assert memory.count() == 0, "a refused edge must not be stored"
    assert memory.neighbours(1) == ()

    first = memory.add(1, 2, "mentions", weight=0.0)
    assert first == GraphEdge(src_id=1, dst_id=2, kind="mentions", weight=0.0)
    memory.add(1, 3, "mentions", weight=1.0)
    assert memory.count() == 2
    # Re-adding the same triple replaces its weight instead of duplicating it.
    memory.add(1, 2, "mentions", weight=0.9)
    assert memory.count() == 2
    edges = memory.neighbours(1)
    assert _dsts(edges) == [3, 2], "the replaced weight orders the edges anew"
    assert {edge.dst_id: edge.weight for edge in edges} == {2: 0.9, 3: 1.0}


def test_sqlite_rejects_bad_edges_without_writing(tmp_path):
    path = tmp_path / "graph.sqlite3"
    adapter = SqliteCTEAdapter(path)
    try:
        with pytest.raises(ValueError):
            adapter.add(1, 2, "related_to")
        with pytest.raises(ValueError):
            adapter.add(1, 2, "mentions", weight=1.5)
        with pytest.raises(ValueError):
            adapter.add(1, 1, "mentions")
        assert adapter.count() == 0
        assert adapter.neighbours(1) == ()

        adapter.add(1, 2, "mentions", weight=0.9)
        assert adapter.count() == 1
        with pytest.raises(ValueError):
            adapter.add(1, 3, "nope")
        assert adapter.count() == 1, "a refused edge must not leave a row behind"
        assert _dsts(adapter.neighbours(1)) == [2]
    finally:
        adapter.close()

    reopened = SqliteCTEAdapter(path, read_only=True)
    try:
        assert reopened.count() == 1
        assert _shape(reopened.neighbours(1)) == [(1, 2, "mentions", 0.9)]
    finally:
        reopened.close()


# ---------------------------------------------------------------------------
# Neighbours: weighted, oriented, deduplicated, deterministic.
# ---------------------------------------------------------------------------


def test_neighbours_are_weighted_oriented_ordered_and_deduplicated():
    graph = InMemoryGraphAdapter()
    graph.add(1, 3, "mentions", weight=0.9)
    graph.add(1, 4, "about_person", weight=0.9)
    graph.add(1, 2, "mentions", weight=0.6)
    graph.add(2, 1, "mentions", weight=0.95)  # reciprocal, heavier
    graph.add(5, 1, "in_project", weight=0.8)  # stored inbound

    edges = graph.neighbours(1, min_weight=0.5)
    assert _dsts(edges) == [2, 4, 3, 5], (
        "heaviest first, then kind, then neighbour id; the reciprocal edge is "
        "reported once at its highest weight"
    )
    assert all(edge.src_id == 1 for edge in edges), "edges are oriented outward"
    assert edges[0].weight == 0.95
    assert _dsts(graph.neighbours(2)) == [1]
    assert graph.neighbours(2)[0].weight == 0.95

    assert _dsts(graph.neighbours(1, min_weight=0.9)) == [2, 4, 3]
    assert _dsts(graph.neighbours(1, min_weight=0.95)) == [2], "boundary is inclusive"
    assert graph.neighbours(1, min_weight=0.96) == ()
    assert graph.neighbours(99) == ()

    reverse = InMemoryGraphAdapter()
    for src, dst, kind, weight in reversed(
        [
            (1, 3, "mentions", 0.9),
            (1, 4, "about_person", 0.9),
            (1, 2, "mentions", 0.6),
            (2, 1, "mentions", 0.95),
            (5, 1, "in_project", 0.8),
        ]
    ):
        reverse.add(src, dst, kind, weight=weight)
    assert reverse.neighbours(1) == edges, "insertion order must not matter"


def test_node_ids_keep_their_type_and_sort_order():
    for adapter in (InMemoryGraphAdapter(), SqliteCTEAdapter()):
        try:
            adapter.add(1, 2, "mentions", weight=0.9)
            adapter.add(1, 10, "mentions", weight=0.9)
            adapter.add(1, "10", "mentions", weight=0.9)
            reached = adapter.traverse(1, depth=1, budget=10, min_weight=0.5)
            assert reached == (2, 10, "10"), (
                "ints sort numerically before strings, and an id keeps its type"
            )
            assert adapter.neighbours(1)[0].dst_id == 2
        finally:
            if hasattr(adapter, "close"):
                adapter.close()


# ---------------------------------------------------------------------------
# Traversal: multi-hop, cycles, boundaries, determinism.
# ---------------------------------------------------------------------------


def _cycle_graph(adapter):
    """a -> b -> {c, d, f(weak)} with a b -> c -> d -> b cycle."""
    adapter.add("a", "b", "mentions", weight=0.9)
    adapter.add("b", "c", "mentions", weight=0.9)
    adapter.add("b", "d", "about_person", weight=0.6)
    adapter.add("b", "f", "mentions", weight=0.4)
    adapter.add("c", "d", "in_project", weight=0.9)
    adapter.add("d", "b", "precedes", weight=0.7)  # closes the cycle
    return adapter


def test_traverse_is_multi_hop_cycle_safe_and_deterministic():
    graph = _cycle_graph(InMemoryGraphAdapter())

    assert graph.traverse("a", depth=1, budget=10, min_weight=0.5) == ("b",)
    assert graph.traverse("a", depth=2, budget=10, min_weight=0.5) == ("b", "c", "d")
    once = graph.traverse("a", depth=10, budget=10, min_weight=0.5)
    assert once == ("b", "c", "d"), "a cycle terminates and never repeats a node"
    assert graph.traverse("a", depth=10, budget=10, min_weight=0.5) == once
    assert "a" not in once, "the start is never returned as a reached node"

    assert graph.traverse("a", depth=10, budget=10, min_weight=0.4) == (
        "b",
        "c",
        "d",
        "f",
    )
    assert graph.traverse("a", depth=10, budget=10, min_weight=0.9) == (
        "b",
        "c",
        "d",
    ), "weight 0.9 stays in; d is reached at hop 3 through c"
    assert graph.traverse("a", depth=10, budget=10, min_weight=0.91) == ()


def test_traverse_respects_depth_and_budget_boundaries():
    graph = _cycle_graph(InMemoryGraphAdapter())

    assert graph.traverse("a", depth=0, budget=10, min_weight=0.5) == ()
    assert graph.traverse("a", depth=-2, budget=10, min_weight=0.5) == ()
    assert graph.traverse("a", depth=10, budget=0, min_weight=0.5) == ()
    assert graph.traverse("a", depth=10, budget=-1, min_weight=0.5) == ()
    assert graph.traverse("a", depth=10, budget=1, min_weight=0.5) == ("b",)
    assert graph.traverse("a", depth=10, budget=2, min_weight=0.5) == ("b", "c")
    assert graph.traverse("a", depth=10, budget=3, min_weight=0.5) == ("b", "c", "d")
    assert graph.traverse("a", depth=10, budget=2, min_weight=0.4) == ("b", "c")

    assert graph.traverse("missing", depth=3, budget=10, min_weight=0.5) == ()
    assert InMemoryGraphAdapter().traverse(
        "a", depth=3, budget=10, min_weight=0.5
    ) == ()


def test_reciprocal_edges_traverse_to_the_neighbour_once():
    graph = InMemoryGraphAdapter()
    graph.add("x", "y", "mentions", weight=0.9)
    graph.add("y", "x", "mentions", weight=0.9)
    assert graph.traverse("x", depth=10, budget=10, min_weight=0.5) == ("y",)


def test_sqlite_traverse_uses_recursive_cte_and_matches_the_memory_adapter(tmp_path):
    path = tmp_path / "graph.sqlite3"
    memory = _cycle_graph(InMemoryGraphAdapter())
    adapter = _cycle_graph(SqliteCTEAdapter(path))
    try:
        assert adapter.traverse("a", depth=1, budget=10, min_weight=0.5) == ("b",)
        assert adapter.traverse("a", depth=2, budget=10, min_weight=0.5) == (
            "b",
            "c",
            "d",
        )
        assert adapter.traverse("a", depth=10, budget=10, min_weight=0.5) == (
            "b",
            "c",
            "d",
        ), "the recursive CTE terminates on the cycle"
        for start in ("a", "b", "c", "d"):
            for depth in (0, 1, 2, 10):
                for budget in (0, 1, 2, 10):
                    for min_weight in (0.4, 0.5, 0.9):
                        assert adapter.traverse(
                            start,
                            depth=depth,
                            budget=budget,
                            min_weight=min_weight,
                        ) == memory.traverse(
                            start,
                            depth=depth,
                            budget=budget,
                            min_weight=min_weight,
                        ), f"{(start, depth, budget, min_weight)}"
            for min_weight in (0.5, 0.9):
                assert adapter.neighbours(start, min_weight=min_weight) == (
                    memory.neighbours(start, min_weight=min_weight)
                )
    finally:
        adapter.close()

    # Multi-hop explicitly: a linear chain answered by the recursive CTE.
    chain = SqliteCTEAdapter()
    try:
        chain.add("x", "y", "mentions", weight=0.9)
        chain.add("y", "z", "mentions", weight=0.9)
        chain.add("z", "w", "mentions", weight=0.9)
        assert chain.traverse("x", depth=1, budget=10, min_weight=0.5) == ("y",)
        assert chain.traverse("x", depth=2, budget=10, min_weight=0.5) == ("y", "z")
        assert chain.traverse("x", depth=3, budget=10, min_weight=0.5) == (
            "y",
            "z",
            "w",
        )
        assert chain.traverse("x", depth=10, budget=2, min_weight=0.5) == ("y", "z")
    finally:
        chain.close()

    # Insertion order does not change what the CTE answers.
    reversed_sqlite = SqliteCTEAdapter()
    try:
        reversed_sqlite.add("d", "b", "precedes", weight=0.7)
        reversed_sqlite.add("c", "d", "in_project", weight=0.9)
        reversed_sqlite.add("b", "f", "mentions", weight=0.4)
        reversed_sqlite.add("b", "d", "about_person", weight=0.6)
        reversed_sqlite.add("b", "c", "mentions", weight=0.9)
        reversed_sqlite.add("a", "b", "mentions", weight=0.9)
        assert reversed_sqlite.traverse(
            "a", depth=10, budget=10, min_weight=0.5
        ) == ("b", "c", "d")
    finally:
        reversed_sqlite.close()


# ---------------------------------------------------------------------------
# Registry and environment resolution.
# ---------------------------------------------------------------------------


def test_duplicate_registration_raises_and_leaves_the_registry_unchanged():
    first = _FakeAdapter("first")
    second = _FakeAdapter("second")
    register_graph_adapter("custom", first)
    assert resolve_graph_adapter("custom") is first
    assert GRAPH_ADAPTERS["custom"] is first

    with pytest.raises(ValueError) as duplicate:
        register_graph_adapter("custom", second)
    assert "custom" in str(duplicate.value)
    assert resolve_graph_adapter("custom") is first, "the shipped entry stays"
    assert GRAPH_ADAPTERS["custom"] is first

    with pytest.raises(ValueError):
        register_graph_adapter("   ", first)
    with pytest.raises(ValueError):
        register_graph_adapter("empty", None)
    with pytest.raises(ValueError):
        register_graph_adapter("shape", object())
    with pytest.raises(ValueError):
        register_graph_adapter("classy", _FakeAdapter)
    for bad in ("empty", "shape", "classy"):
        assert bad not in GRAPH_ADAPTERS, "a refused registration stores nothing"

    register_graph_adapter(" Padded ", first)
    assert resolve_graph_adapter("padded") is first
    with pytest.raises(ValueError):
        register_graph_adapter("PADDED", second)
    assert resolve_graph_adapter("PADDED") is first

    with pytest.raises(ValueError) as unknown:
        resolve_graph_adapter("missing")
    assert "missing" in str(unknown.value)
    assert "memory" in str(unknown.value) and "sqlite" in str(unknown.value)


def test_configured_graph_adapter_resolves_injectable_env():
    memory = resolve_graph_adapter("memory")
    assert isinstance(memory, InMemoryGraphAdapter)
    assert resolve_graph_adapter("sqlite") is GRAPH_ADAPTERS["sqlite"]
    assert isinstance(resolve_graph_adapter("sqlite"), SqliteCTEAdapter)

    assert configured_graph_adapter({}) is None
    for blank in ("", "   "):
        assert configured_graph_adapter({GRAPH_ADAPTER_ENV: blank}) is None
    for off in ("off", "OFF", "-", " - "):
        assert configured_graph_adapter({GRAPH_ADAPTER_ENV: off}) is None
    assert configured_graph_adapter({GRAPH_ADAPTER_ENV: "memory"}) is memory
    assert configured_graph_adapter({GRAPH_ADAPTER_ENV: " MEMORY "}) is memory
    assert configured_graph_adapter({GRAPH_ADAPTER_ENV: "sqlite"}) is GRAPH_ADAPTERS[
        "sqlite"
    ]

    with pytest.raises(ValueError) as unknown:
        configured_graph_adapter({GRAPH_ADAPTER_ENV: "neo4j"})
    assert "neo4j" in str(unknown.value)
    assert GRAPH_ADAPTER_ENV in str(unknown.value)
    assert "memory" in str(unknown.value) and "sqlite" in str(unknown.value)

    # The explicit mapping wins over the process environment; env=None reads it.
    monkeypatch = pytest.MonkeyPatch()
    try:
        monkeypatch.setenv(GRAPH_ADAPTER_ENV, "memory")
        assert configured_graph_adapter({}) is None
        assert configured_graph_adapter() is memory
        monkeypatch.setenv(GRAPH_ADAPTER_ENV, "off")
        assert configured_graph_adapter() is None
        monkeypatch.delenv(GRAPH_ADAPTER_ENV, raising=False)
        assert configured_graph_adapter() is None
    finally:
        monkeypatch.undo()


# ---------------------------------------------------------------------------
# SQLite file discipline: read-only, corrupt and foreign databases.
# ---------------------------------------------------------------------------


def test_read_only_never_creates_or_writes_the_file(tmp_path):
    missing = tmp_path / "absent.sqlite3"
    absent = SqliteCTEAdapter(missing, read_only=True)
    try:
        assert absent.is_available() is False
        assert absent.neighbours("a") == ()
        assert absent.traverse("a", depth=3, budget=10, min_weight=0.5) == ()
        assert not missing.exists(), "a read must never create state"
    finally:
        absent.close()
    assert not missing.exists()
    assert list(tmp_path.iterdir()) == []

    path = tmp_path / "graph.sqlite3"
    writer = SqliteCTEAdapter(path)
    writer.add(1, 2, "mentions", weight=0.9)
    writer.add(2, 3, "in_project", weight=0.8)
    writer.close()
    before = path.read_bytes()
    listing_before = sorted(entry.name for entry in tmp_path.iterdir())

    reader = SqliteCTEAdapter(path, read_only=True)
    try:
        assert reader.is_available() is True
        assert _shape(reader.neighbours(1)) == [(1, 2, "mentions", 0.9)]
        assert reader.traverse(1, depth=2, budget=10, min_weight=0.5) == (2, 3)
        with pytest.raises(GraphReadOnlyError):
            reader.add(1, 4, "mentions", weight=0.9)
        assert reader.count() == 2, "the refused write changed nothing"
        assert _dsts(reader.neighbours(1)) == [2]
        assert reader.traverse(1, depth=2, budget=10, min_weight=0.5) == (2, 3)
    finally:
        reader.close()
    assert path.read_bytes() == before, "the read path must not write the file"
    assert sorted(entry.name for entry in tmp_path.iterdir()) == listing_before

    no_path_reader = SqliteCTEAdapter(None, read_only=True)
    try:
        assert no_path_reader.is_available() is False
        assert no_path_reader.neighbours("a") == ()
    finally:
        no_path_reader.close()


def test_corrupt_database_degrades_without_raising_and_serves_the_fallback(tmp_path):
    corrupt = tmp_path / "corrupt.sqlite3"
    corrupt.write_bytes(b"this is definitely not a sqlite database\n" * 8)
    before = corrupt.read_bytes()

    broken = SqliteCTEAdapter(corrupt, read_only=True)
    try:
        assert broken.is_available() is False
        assert isinstance(broken.last_error, str) and broken.last_error
        assert broken.neighbours("a") == ()
        assert broken.traverse("a", depth=3, budget=5, min_weight=0.5) == ()
    finally:
        broken.close()
    assert corrupt.read_bytes() == before

    fallback = InMemoryGraphAdapter()
    fallback.add(1, 2, "mentions", weight=0.9)
    fallback.add(2, 3, "in_project", weight=0.8)
    served = SqliteCTEAdapter(corrupt, read_only=True, fallback=fallback)
    try:
        assert served.is_available() is False
        assert _shape(served.neighbours(1)) == _shape(fallback.neighbours(1))
        assert served.traverse(1, depth=2, budget=10, min_weight=0.5) == (
            2,
            3,
        ) == fallback.traverse(1, depth=2, budget=10, min_weight=0.5)
    finally:
        served.close()
    assert corrupt.read_bytes() == before

    # A missing read-only file never empties a fallback's result either.
    absent_fallback = SqliteCTEAdapter(
        tmp_path / "absent.sqlite3", read_only=True, fallback=fallback
    )
    try:
        assert absent_fallback.traverse(1, depth=2, budget=10, min_weight=0.5) == (2, 3)
    finally:
        absent_fallback.close()

    # A valid SQLite file without the adjacency table is unavailable, not fatal.
    foreign = tmp_path / "foreign.sqlite3"
    connection = sqlite3.connect(foreign)
    connection.execute("CREATE TABLE something_else (a INTEGER)")
    connection.execute("INSERT INTO something_else VALUES (7)")
    connection.commit()
    connection.close()
    foreign_before = foreign.read_bytes()
    other = SqliteCTEAdapter(foreign, read_only=True, fallback=fallback)
    try:
        assert other.is_available() is False
        assert other.neighbours("a") == () or other.neighbours("a") == fallback.neighbours("a")
        assert other.traverse(1, depth=2, budget=10, min_weight=0.5) == (2, 3)
    finally:
        other.close()
    assert foreign.read_bytes() == foreign_before

    # Opening a corrupt file for writing must not raise at construction either.
    writable = SqliteCTEAdapter(corrupt)
    try:
        assert writable.is_available() is False
        assert writable.neighbours("a") == ()
        assert writable.traverse("a", depth=2, budget=5, min_weight=0.5) == ()
    finally:
        writable.close()


# ---------------------------------------------------------------------------
# adapt_relations: duck typing over the existing relations(callable) seam.
# ---------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class _FakeRelation:
    src_id: object
    dst_id: object
    kind: str
    weight: float = 0.5


class _FakeRelationsSource:
    """Only ``relations`` exists: no ``neighbours``, ``expand`` or class knowledge."""

    def __init__(self, rows):
        self.rows = list(rows)
        self.calls = []

    def relations(self, fact_id, *, min_weight=DEFAULT_MIN_WEIGHT):
        self.calls.append((fact_id, min_weight))
        # Deliberately ignores min_weight: the adapter itself must filter.
        return [
            row
            for row in self.rows
            if row.src_id == fact_id or row.dst_id == fact_id
        ]


class _MinimalRelationsSource:
    """A duck type whose ``relations`` takes only the fact id."""

    def __init__(self, rows):
        self.rows = list(rows)
        self.calls = []

    def relations(self, fact_id):
        self.calls.append(fact_id)
        return [
            row
            for row in self.rows
            if row.src_id == fact_id or row.dst_id == fact_id
        ]


_FAKE_ROWS = (
    _FakeRelation("a", "b", "mentions", 0.9),
    _FakeRelation("b", "c", "in_project", 0.8),
    _FakeRelation("b", "d", "precedes", 0.7),
    _FakeRelation("c", "a", "mentions", 0.9),  # cycle back to the start
    _FakeRelation("a", "z", "mentions", 0.4),  # below the threshold
)


def test_adapt_relations_wraps_a_duck_typed_source():
    source = _FakeRelationsSource(_FAKE_ROWS)
    adapter = adapt_relations(source)
    assert adapter.name == "relations"
    assert isinstance(adapter, GraphPort)

    edges = adapter.neighbours("a", min_weight=0.5)
    assert _shape(edges) == [
        ("a", "b", "mentions", 0.9),
        ("a", "c", "mentions", 0.9),
    ], "oriented outward and filtered by the adapter, not the source"
    assert source.calls, "the source's own relations() was the only read"

    assert adapter.traverse("a", depth=2, budget=10, min_weight=0.5) == (
        "b",
        "c",
        "d",
    )
    assert adapter.traverse("a", depth=10, budget=10, min_weight=0.5) == (
        "b",
        "c",
        "d",
    ), "the cycle back to the start terminates"
    assert adapter.traverse("a", depth=10, budget=2, min_weight=0.5) == ("b", "c")
    assert adapter.traverse("a", depth=10, budget=10, min_weight=0.85) == (
        "b",
        "c",
    )


def test_adapt_relations_accepts_a_bound_method_and_an_older_signature():
    source = _FakeRelationsSource(_FAKE_ROWS)
    bound = adapt_relations(source.relations)
    assert _dsts(bound.neighbours("a")) == ["b", "c"]
    assert source.calls, "the bound method is what was wrapped"

    minimal = _MinimalRelationsSource(_FAKE_ROWS)
    adapter = adapt_relations(minimal)
    assert _shape(adapter.neighbours("b")) == [
        ("b", "a", "mentions", 0.9),
        ("b", "c", "in_project", 0.8),
        ("b", "d", "precedes", 0.7),
    ]
    assert minimal.calls == ["b"], "called without a keyword it does not declare"

    def relations(fact_id, *, min_weight=DEFAULT_MIN_WEIGHT):
        return [
            row
            for row in _FAKE_ROWS
            if fact_id in (row.src_id, row.dst_id)
        ]

    plain_callable = adapt_relations(relations)
    assert _dsts(plain_callable.neighbours("a", min_weight=0.5)) == ["b", "c"]

    with pytest.raises(TypeError):
        adapt_relations(object())
    with pytest.raises(TypeError):
        adapt_relations(None)


def test_adapt_relations_does_not_need_the_real_memory_graph_class():
    fake = SimpleNamespace(
        relations=lambda fact_id, **kwargs: [
            _FakeRelation("n1", "n2", "mentions", 0.9)
        ]
        if fact_id == "n1"
        else []
    )
    adapter = adapt_relations(fake.relations)
    assert adapter.traverse("n1", depth=2, budget=10, min_weight=0.5) == ("n2",)


# ---------------------------------------------------------------------------
# Dependency and compatibility boundaries.
# ---------------------------------------------------------------------------


def test_no_neo4j_adapter_is_registered_and_no_forbidden_dependency_is_imported():
    assert "neo4j" not in GRAPH_ADAPTERS
    assert all("neo4j" not in key.lower() for key in GRAPH_ADAPTERS)
    assert all(
        "neo4j" not in str(getattr(adapter, "name", "")).lower()
        for adapter in GRAPH_ADAPTERS.values()
    )
    with pytest.raises(ValueError):
        resolve_graph_adapter("neo4j")
    with pytest.raises(ValueError):
        configured_graph_adapter({GRAPH_ADAPTER_ENV: "neo4j"})

    source = (REPO / "src" / "graph_ports.py").read_text(encoding="utf-8")
    lowered = source.lower()
    for token in ("neo4j", "cypher", "networkx", "engram"):
        assert token not in lowered, f"graph_ports.py must not mention {token!r}"
    for line in ("import memory_graph", "from memory_graph"):
        assert line not in lowered, "the module must document the seam, never import it"
    assert "WITH RECURSIVE" in source, "the SQLite traversal must be a recursive CTE"
    assert "UNION" in source, "cycle-safe recursion needs UNION, not UNION ALL"

    tree = ast.parse(source)
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module.split(".")[0])
    assert imported, "the module does import something"
    assert imported.isdisjoint(FORBIDDEN_MODULES)
    assert imported <= set(sys.stdlib_module_names), (
        f"stdlib-only module, found non-stdlib imports: {sorted(imported - set(sys.stdlib_module_names))}"
    )
    assert "neo4j" not in sys.modules

    script = (
        "import sys\n"
        f"sys.path.insert(0, {SRC!r})\n"
        "import graph_ports as g\n"
        "mem = g.InMemoryGraphAdapter()\n"
        "mem.add('a', 'b', 'mentions', weight=0.9)\n"
        "assert mem.traverse('a', depth=2, budget=5, min_weight=0.5) == ('b',)\n"
        "sq = g.SqliteCTEAdapter()\n"
        "sq.add('a', 'b', 'mentions', weight=0.9)\n"
        "assert sq.traverse('a', depth=2, budget=5, min_weight=0.5) == ('b',)\n"
        "sq.close()\n"
        "class S:\n"
        "    def relations(self, fact_id, **kwargs):\n"
        "        return []\n"
        "assert g.adapt_relations(S()).neighbours('a') == ()\n"
        "forbidden = " + repr(sorted(FORBIDDEN_MODULES)) + "\n"
        "present = sorted(m for m in forbidden if m in sys.modules)\n"
        "print('ok')\n"
        "print(','.join(present))\n"
    )
    completed = subprocess.run(
        [sys.executable, "-c", script],
        cwd=str(REPO),
        env={"PYTHONPATH": SRC, "PYTHONDONTWRITEBYTECODE": "1"},
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
    lines = completed.stdout.splitlines()
    assert lines[0] == "ok"
    assert lines[1] == "", f"forbidden modules imported: {lines[1]}"


def test_project_dependencies_stay_empty():
    data = tomllib.loads((REPO / "pyproject.toml").read_text(encoding="utf-8"))
    assert data["project"]["dependencies"] == []
    assert "neo4j" not in str(data["project"]).lower()
