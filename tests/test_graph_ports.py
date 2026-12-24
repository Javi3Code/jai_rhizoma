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
  duck typing, with no import of ``src/rhizoma/memory/memory_graph.py`` and no knowledge of its
  class;
* ``ExpandPortAdapter`` is the opt-in bridge to the one-hop ``relationships``
  slot of ``SmartRetrieval``: a plain object over ``port.traverse`` that returns
  a local ``PortExpansion`` twin of ``Expansion``, defaults to ``depth=1`` and
  degrades without raising or emptying the caller's results;
* no graph-database driver, no query language strings, no service and no
  network: the registry has no adapter named ``neo4j`` and importing the module
  pulls no forbidden dependency into ``sys.modules``.
"""

import ast
import dataclasses
import inspect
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
    GRAPH_ADAPTER_LEGACY_ENV,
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
    assert GRAPH_ADAPTER_ENV == "RHIZOMA_GRAPH_ADAPTER"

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


def test_rhizoma_graph_adapter_is_the_head_and_the_legacy_name_still_works():
    """``RHIZOMA_GRAPH_ADAPTER`` wins over ``JAI_CTX_GRAPH_ADAPTER`` (T1, S1),
    and the legacy name keeps resolving when the new head is absent (S4)."""
    memory = resolve_graph_adapter("memory")
    assert (
        configured_graph_adapter(
            {GRAPH_ADAPTER_ENV: "memory", GRAPH_ADAPTER_LEGACY_ENV: "sqlite"}
        )
        is memory
    ), "the Rhizoma head must win over the legacy variable"
    assert configured_graph_adapter({GRAPH_ADAPTER_LEGACY_ENV: "memory"}) is memory
    assert GRAPH_ADAPTER_LEGACY_ENV == "JAI_CTX_GRAPH_ADAPTER"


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

    # Opt-in (T9 / S8): the default registry ships no neo4j entry and both
    # lookups raise above, but an explicit registration makes them resolve.
    from neo4j_port import Neo4jGraphAdapter, register_neo4j_adapter

    class _FakeDriver:
        def session(self, database=None):
            raise AssertionError("registration must not connect")

        def close(self):
            pass

    opt_in = register_neo4j_adapter(driver=_FakeDriver())
    try:
        assert isinstance(opt_in, Neo4jGraphAdapter)
        assert resolve_graph_adapter("neo4j") is opt_in
        assert configured_graph_adapter({GRAPH_ADAPTER_ENV: "neo4j"}) is opt_in
    finally:
        GRAPH_ADAPTERS.pop("neo4j", None)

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


# ---------------------------------------------------------------------------
# ExpandPortAdapter: the opt-in bridge to the one-hop relationships slot.
# ---------------------------------------------------------------------------


def _port_chain(*triples):
    """An in-memory port built from ``(src, dst, kind, weight)`` triples."""
    graph = InMemoryGraphAdapter()
    for src, dst, kind, weight in triples:
        graph.add(src, dst, kind, weight=weight)
    return graph


def _slot_consumer(relationships, facts, pool_ids):
    """Mirrors exactly what ``SmartRetrieval`` reads from the slot.

    ``src/rhizoma_core.py:772-810`` calls ``relationships.expand(facts)`` and
    then reads only ``.added`` (each entry's ``dst_id``) and ``.candidates``
    through ``len``; ``.facts`` is the other field of the expansion twin. No
    other attribute is touched, so this fake pins the structural contract.
    """
    expansion = relationships.expand(facts)
    direct_ids = set(facts)
    added = []
    for relation in getattr(expansion, "added", ()) or ():
        if relation.dst_id in direct_ids:
            continue
        if relation.dst_id not in pool_ids:
            continue
        added.append(relation.dst_id)
    diagnostics = {
        "facts": len(getattr(expansion, "facts", ()) or ()),
        "candidates": len(getattr(expansion, "candidates", ()) or ()),
        "added": len(added),
    }
    return added, diagnostics


class _RecordingPort:
    """A port answering ``traverse`` from a dict and recording every call."""

    def __init__(self, reached=None, name="recording", fail_on=()):
        self._reached = dict(reached or {})
        self._name = name
        self._fail_on = set(fail_on)
        self.calls = []
        self.neighbour_calls = []

    @property
    def name(self):
        return self._name

    def neighbours(self, node, *, min_weight=DEFAULT_MIN_WEIGHT):
        self.neighbour_calls.append((node, min_weight))
        return ()

    def traverse(self, start, *, depth, budget, min_weight=DEFAULT_MIN_WEIGHT):
        self.calls.append((start, depth, budget, min_weight))
        if start in self._fail_on:
            raise RuntimeError("port is down")
        return tuple(self._reached.get(start, ()))[: int(budget)]


class _NonePort:
    """A port whose ``traverse`` answers ``None`` instead of an iterable."""

    name = "none"

    def neighbours(self, node, *, min_weight=DEFAULT_MIN_WEIGHT):
        return ()

    def traverse(self, start, *, depth, budget, min_weight=DEFAULT_MIN_WEIGHT):
        return None


class _FlakyPort:
    """A port whose first read fails and whose second read succeeds."""

    name = "flaky"

    def __init__(self):
        self.calls = 0

    def neighbours(self, node, *, min_weight=DEFAULT_MIN_WEIGHT):
        return ()

    def traverse(self, start, *, depth, budget, min_weight=DEFAULT_MIN_WEIGHT):
        self.calls += 1
        if self.calls == 1:
            raise RuntimeError("first read failed")
        return ("ok",)


def test_expand_port_adapter_satisfies_the_relationships_slot_structurally():
    graph = _port_chain(("a", "b", "mentions", 0.9))
    adapter = graph_ports.ExpandPortAdapter(graph)

    assert graph_ports.ExpandPortAdapter.__bases__ == (object,), (
        "a plain object; no base class is inherited"
    )
    assert not isinstance(adapter, graph_ports.GraphPort), (
        "the bridge is a consumer-side slot, not a GraphPort"
    )
    assert adapter.name == "expand:memory"
    nameless = SimpleNamespace(traverse=lambda start, **kwargs: ())
    assert graph_ports.ExpandPortAdapter(nameless).name == "expand:port"

    fields = [field.name for field in dataclasses.fields(graph_ports.PortExpansion)]
    assert fields == ["facts", "candidates", "added"], (
        "the structural twin of Expansion keeps the same three field names"
    )
    assert graph_ports.PortExpansion() == graph_ports.PortExpansion(
        facts=(), candidates=(), added=()
    )
    with pytest.raises(dataclasses.FrozenInstanceError):
        graph_ports.PortExpansion().facts = ("x",)

    expand_signature = inspect.signature(graph_ports.ExpandPortAdapter.expand)
    assert list(expand_signature.parameters) == [
        "self",
        "facts",
        "per_fact",
        "total_factor",
        "min_weight",
        "excluded",
    ]
    for name in ("per_fact", "total_factor", "min_weight", "excluded"):
        parameter = expand_signature.parameters[name]
        assert parameter.kind is inspect.Parameter.KEYWORD_ONLY
        assert parameter.default is None
    init_signature = inspect.signature(graph_ports.ExpandPortAdapter)
    assert list(init_signature.parameters) == [
        "port",
        "depth",
        "per_fact",
        "total_factor",
        "min_weight",
    ]
    assert init_signature.parameters["depth"].default == 1
    assert init_signature.parameters["per_fact"].default == 3
    assert init_signature.parameters["total_factor"].default == 2
    assert init_signature.parameters["min_weight"].default == 0.5

    added, diagnostics = _slot_consumer(adapter, ["a"], {"a", "b"})
    assert added == ["b"]
    assert diagnostics == {"facts": 1, "candidates": 1, "added": 1}

    assert "expand" not in GRAPH_ADAPTERS, "never wired by default"
    with pytest.raises(ValueError):
        resolve_graph_adapter("expand")
    with pytest.raises(ValueError):
        configured_graph_adapter({GRAPH_ADAPTER_ENV: "expand"})


def test_expand_port_adapter_rejects_a_broken_port_without_touching_it():
    graph = _port_chain(("a", "b", "mentions", 0.9))
    for bad in (None, object(), InMemoryGraphAdapter):
        with pytest.raises(TypeError):
            graph_ports.ExpandPortAdapter(bad)
    assert graph.count() == 1, "a refused port leaves the graph untouched"
    assert _dsts(graph.neighbours("a")) == ["b"]


def test_expand_defaults_to_one_hop_equal_to_direct_neighbours():
    graph = _cycle_graph(InMemoryGraphAdapter())
    adapter = graph_ports.ExpandPortAdapter(graph)
    assert adapter.depth == 1, "one hop is the default, never a silent multi-hop"

    expansion = adapter.expand(["a"])
    assert expansion.facts == ("a",)
    assert _dsts(expansion.added) == ["b"] == _dsts(
        graph.neighbours("a", min_weight=DEFAULT_MIN_WEIGHT)
    ), "the default expansion reproduces the direct neighbours"
    assert "c" not in _dsts(expansion.added), "a second hop is not taken by default"
    assert "d" not in _dsts(expansion.added)
    assert _dsts(expansion.candidates) == ["b"]

    aligned = _port_chain(("a", "b", "mentions", 0.9), ("a", "c", "mentions", 0.5))
    assert (
        _dsts(graph_ports.ExpandPortAdapter(aligned).expand(["a"]).added)
        == _dsts(aligned.neighbours("a", min_weight=DEFAULT_MIN_WEIGHT))
        == ["b", "c"]
    )

    weak = _port_chain(("a", "z", "mentions", 0.4))
    assert graph_ports.ExpandPortAdapter(weak).expand(["a"]).added == (), (
        "depth=1 keeps the default min_weight of 0.5"
    )
    assert _dsts(
        graph_ports.ExpandPortAdapter(weak, min_weight=0.4).expand(["a"]).added
    ) == ["z"]

    recording = _RecordingPort({"a": ["b"]})
    empty = graph_ports.ExpandPortAdapter(recording).expand([])
    assert empty == graph_ports.PortExpansion()
    assert recording.calls == [], "no facts means no read of the port"
    deduped = graph_ports.ExpandPortAdapter(recording).expand(["a", "a"])
    assert deduped.facts == ("a",), "duplicate facts are read once"
    assert len(recording.calls) == 1
    assert recording.calls[0][1:] == (1, 3 + 1, 0.5), (
        "traverse is called with the adapter's depth, a bounded read and min_weight"
    )
    assert recording.neighbour_calls == [], "the bridge delegates to traverse only"


def test_expand_takes_multi_hop_only_when_the_caller_asks_for_depth():
    graph = _port_chain(
        ("x", "y", "mentions", 0.9),
        ("y", "z", "mentions", 0.9),
        ("z", "w", "mentions", 0.9),
    )
    assert _dsts(graph_ports.ExpandPortAdapter(graph).expand(["x"]).added) == ["y"]

    two_hop = graph_ports.ExpandPortAdapter(graph, depth=2)
    assert two_hop.depth == 2
    expansion = two_hop.expand(["x"])
    assert expansion.facts == ("x",)
    assert _dsts(expansion.added) == ["y", "z"], "hop order, and never a third hop"
    assert _dsts(expansion.candidates) == ["y", "z"]

    three_hop = graph_ports.ExpandPortAdapter(
        graph, depth=3, per_fact=5, total_factor=10
    )
    assert _dsts(three_hop.expand(["x"]).added) == ["y", "z", "w"]
    capped = graph_ports.ExpandPortAdapter(graph, depth=3)
    assert _dsts(capped.expand(["x"]).added) == ["y", "z"], (
        "a deeper walk still honours the 2·len(facts) default budget"
    )

    reverse = _port_chain(
        ("z", "w", "mentions", 0.9),
        ("y", "z", "mentions", 0.9),
        ("x", "y", "mentions", 0.9),
    )
    assert (
        graph_ports.ExpandPortAdapter(reverse, depth=3).expand(["x"]).added
        == graph_ports.ExpandPortAdapter(graph, depth=3).expand(["x"]).added
    ), "insertion order never changes a multi-hop expansion"

    sqlite_port = SqliteCTEAdapter()
    try:
        sqlite_port.add("x", "y", "mentions", weight=0.9)
        sqlite_port.add("y", "z", "mentions", weight=0.9)
        sqlite_port.add("z", "w", "mentions", weight=0.9)
        assert (
            graph_ports.ExpandPortAdapter(sqlite_port, depth=2).expand(["x"])
            == expansion
        ), "the recursive-CTE port bridges identically to the in-memory port"
    finally:
        sqlite_port.close()


def test_expand_budget_per_fact_excluded_and_min_weight_boundaries():
    graph = _port_chain(
        ("a", "b", "mentions", 0.9),
        ("a", "c", "mentions", 0.9),
        ("a", "d", "mentions", 0.9),
        ("a", "e", "mentions", 0.9),
        ("a", "f", "mentions", 0.9),
    )
    adapter = graph_ports.ExpandPortAdapter(graph)
    assert adapter.per_fact == 3
    assert adapter.total_factor == 2
    assert adapter.min_weight == 0.5

    total_capped = adapter.expand(["a"])
    assert _dsts(total_capped.added) == ["b", "c"], (
        "2·len(facts) total budget binds before the per-fact cap"
    )
    per_fact_read = adapter.expand(["a"], per_fact=3, total_factor=10)
    assert _dsts(per_fact_read.added) == ["b", "c", "d"]
    assert len(per_fact_read.candidates) >= len(per_fact_read.added)
    assert _dsts(adapter.expand(["a"], per_fact=1, total_factor=10).added) == ["b"]

    recording = _RecordingPort({"a": ["b", "c"]})
    zero_per_fact = graph_ports.ExpandPortAdapter(recording, per_fact=0)
    assert zero_per_fact.expand(["a"]) == graph_ports.PortExpansion(facts=("a",))
    assert recording.calls == [], "a degenerate budget does not read the port"
    assert (
        graph_ports.ExpandPortAdapter(recording, total_factor=0).expand(["a"]).added
        == ()
    )
    assert recording.calls == []
    assert adapter.expand(["a"], per_fact=0).added == ()
    assert adapter.expand(["a"], total_factor=-1).added == ()
    assert adapter.per_fact == 3 and adapter.total_factor == 2, (
        "per-call overrides never mutate the adapter"
    )

    pair = _port_chain(
        ("a", "a1", "mentions", 0.9),
        ("a", "a2", "mentions", 0.9),
        ("a", "a3", "mentions", 0.9),
        ("b", "b1", "mentions", 0.9),
        ("b", "b2", "mentions", 0.9),
        ("b", "b3", "mentions", 0.9),
    )
    by_rank = graph_ports.ExpandPortAdapter(pair).expand(["b", "a"])
    assert by_rank.facts == ("b", "a")
    assert _dsts(by_rank.added) == ["b1", "b2", "b3", "a1"], (
        "facts are visited in the caller's rank order, then the total cap binds"
    )

    excluded_graph = _port_chain(
        ("a", "x", "mentions", 0.9),
        ("a", "y", "mentions", 0.9),
        ("a", "z", "mentions", 0.9),
    )
    excluded_adapter = graph_ports.ExpandPortAdapter(
        excluded_graph, per_fact=3, total_factor=10
    )
    expansion = excluded_adapter.expand(["a"], excluded={"x"})
    assert _dsts(expansion.added) == ["y", "z"], "an excluded id is never added"
    assert "x" in _dsts(expansion.candidates), "the read still reports what it saw"
    assert _dsts(excluded_adapter.expand(["a"], excluded=("x",)).added) == ["y", "z"]
    assert _dsts(
        excluded_adapter.expand(["a"], excluded=("x", "y", "z")).added
    ) == []
    assert _dsts(excluded_adapter.expand(["a"], excluded={"a"}).added) == [
        "x",
        "y",
        "z",
    ], "a direct fact is always excluded, its neighbours are not"

    boundary = _port_chain(
        ("p", "q", "mentions", 0.5), ("p", "r", "mentions", 0.49)
    )
    assert _dsts(graph_ports.ExpandPortAdapter(boundary).expand(["p"]).added) == [
        "q"
    ], "0.5 is inclusive, 0.49 is refused"
    assert _dsts(
        graph_ports.ExpandPortAdapter(boundary, min_weight=0.49)
        .expand(["p"])
        .added
    ) == ["q", "r"]
    strict = graph_ports.ExpandPortAdapter(boundary, min_weight=0.9)
    assert strict.expand(["p"]).added == ()
    assert _dsts(strict.expand(["p"], min_weight=0.5).added) == ["q"]
    assert strict.min_weight == 0.9, "a per-call threshold never mutates the adapter"
    assert boundary.count() == 2, "expanding never writes to the port"


def test_expand_terminates_on_cycles_and_reports_each_target_once():
    graph = _port_chain(
        ("a", "b", "mentions", 0.9),
        ("b", "c", "mentions", 0.9),
        ("c", "a", "mentions", 0.9),
        ("b", "d", "mentions", 0.9),
    )
    adapter = graph_ports.ExpandPortAdapter(
        graph, depth=10, per_fact=10, total_factor=10
    )
    expansion = adapter.expand(["a"])
    assert _dsts(expansion.added) == ["b", "c", "d"]
    assert len(set(_dsts(expansion.added))) == len(expansion.added), (
        "no target repeats"
    )
    assert "a" not in _dsts(expansion.added), (
        "the cycle's return to the start adds nothing"
    )
    assert adapter.expand(["a"]) == expansion, "the same read answers identically"
    assert _dsts(adapter.expand(["a", "b"]).added) == ["c", "d"], (
        "a target reached from two direct facts is added once"
    )

    self_loop = _port_chain(("a", "b", "mentions", 0.9), ("b", "a", "mentions", 0.9))
    assert _dsts(
        graph_ports.ExpandPortAdapter(self_loop, depth=10).expand(["a"]).added
    ) == ["b"], "a two-node cycle adds its neighbour once"


def test_expand_degrades_when_the_port_is_broken_or_unavailable():
    broken = _RecordingPort({}, fail_on={"a"})
    adapter = graph_ports.ExpandPortAdapter(broken)
    expansion = adapter.expand(["a"])
    assert expansion.facts == ("a",)
    assert expansion.candidates == () and expansion.added == ()
    assert "RuntimeError" in adapter.last_error
    assert "port is down" in adapter.last_error

    direct = [{"id": "a", "score": 0.9}]
    kept = direct + [relation.dst_id for relation in expansion.added]
    assert [item["id"] for item in kept] == ["a"], (
        "a broken port never empties the caller's result set"
    )
    added, diagnostics = _slot_consumer(adapter, ["a"], {"a", "b"})
    assert added == []
    assert diagnostics == {"facts": 1, "candidates": 0, "added": 0}

    none_port = graph_ports.ExpandPortAdapter(_NonePort())
    assert none_port.expand(["a"]).added == ()
    assert "TypeError" in none_port.last_error

    partial = graph_ports.ExpandPortAdapter(
        _RecordingPort({"good": ("g1",)}, fail_on={"bad"})
    )
    partial_expansion = partial.expand(["bad", "good"])
    assert _dsts(partial_expansion.added) == ["g1"], (
        "one failing fact costs its read, not the other facts' additions"
    )
    assert partial.last_error is not None

    flaky = _FlakyPort()
    recovered = graph_ports.ExpandPortAdapter(flaky)
    assert recovered.expand(["a"]).added == ()
    assert recovered.last_error is not None
    second = recovered.expand(["a"])
    assert _dsts(second.added) == ["ok"]
    assert recovered.last_error is None, (
        "a healthy read clears the previous degradation"
    )


def test_expand_against_a_read_only_port_never_writes(tmp_path):
    path = tmp_path / "graph.sqlite3"
    writer = SqliteCTEAdapter(path)
    writer.add("a", "b", "mentions", weight=0.9)
    writer.add("b", "c", "in_project", weight=0.8)
    writer.close()
    before = path.read_bytes()
    listing_before = sorted(entry.name for entry in tmp_path.iterdir())

    reader = SqliteCTEAdapter(path, read_only=True)
    try:
        adapter = graph_ports.ExpandPortAdapter(reader, depth=2)
        assert _dsts(adapter.expand(["a"]).added) == ["b", "c"]
        with pytest.raises(GraphReadOnlyError):
            reader.add("a", "c", "mentions", weight=0.9)
        assert _dsts(adapter.expand(["a"], excluded={"b"}).added) == ["c"]
        assert reader.count() == 2
    finally:
        reader.close()
    assert path.read_bytes() == before, "an expansion never writes the graph file"
    assert sorted(entry.name for entry in tmp_path.iterdir()) == listing_before

    missing_dir = tmp_path / "absent"
    missing_dir.mkdir()
    missing = missing_dir / "absent.sqlite3"
    absent = SqliteCTEAdapter(missing, read_only=True)
    try:
        expansion = graph_ports.ExpandPortAdapter(absent).expand(["a"])
        assert expansion == graph_ports.PortExpansion(facts=("a",))
        assert not missing.exists(), "an unavailable port is still never created"
    finally:
        absent.close()
    assert list(missing_dir.iterdir()) == []


def test_graph_ports_never_imports_memory_graph_or_smart_retrieval():
    source = (REPO / "src" / "graph_ports.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module.split(".")[0])
    assert imported.isdisjoint({"memory_graph", "smart_retrieval"}), (
        "the module documents the seam, it never imports either side of it"
    )

    script = (
        "import sys\n"
        f"sys.path.insert(0, {SRC!r})\n"
        "import graph_ports as g\n"
        "class P:\n"
        "    name = 'p'\n"
        "    def neighbours(self, node, *, min_weight=0.5):\n"
        "        return ()\n"
        "    def traverse(self, start, *, depth, budget, min_weight=0.5):\n"
        "        return ('b',)\n"
        "exp = g.ExpandPortAdapter(P()).expand(['a'])\n"
        "assert [r.dst_id for r in exp.added] == ['b']\n"
        "forbidden = ('memory_graph', 'smart_retrieval')\n"
        "print('ok')\n"
        "print(','.join(sorted(m for m in forbidden if m in sys.modules)))\n"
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
