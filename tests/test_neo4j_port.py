"""Opt-in local Neo4j ``GraphPort`` adapter (T9 / S8).

The rules pinned here, and nothing else:

* the adapter is opt-in and lazy: importing ``neo4j_port`` and registering the
  adapter never imports the ``neo4j`` package and never connects; the driver is
  created on first use, or injected by the caller for tests;
* when the ``neo4j`` package is missing, the first use raises
  ``GraphAdapterUnavailableError`` naming the install hint
  ``pip install 'neo4j>=5,<6'``;
* ``neighbours`` and ``traverse`` answer with exactly the ``GraphPort``
  semantics of ``src/graph_ports.py``: deterministic order, reciprocal edges
  deduplicated at their highest weight, closed relation vocabulary, weights in
  ``[0.0, 1.0]``, cycle-safe bounded traversal that never returns the start and
  short-circuits on ``depth <= 0`` or ``budget <= 0`` without touching the
  driver;
* the Cypher shape is the one verified in the Docker spike: undirected
  variable-length patterns with ``WHERE r.kind IN $kinds AND coalesce(r.weight,
  0.0) >= $min_weight``, ``WITH n, min(length(p)) AS hop``, ``ORDER BY hop,
  n.key`` and ``LIMIT $budget``; ``shortestPath`` is never used because it
  ignores the weight predicate when choosing the path;
* the registry entry is registered only by an explicit
  ``register_neo4j_adapter`` call, a duplicate name raises, and the shipped
  default registry keeps no ``neo4j`` entry.

Every test here runs against a fake driver: no real ``neo4j`` import, no
network, no server.
"""

import ast
import sys
import tomllib
from pathlib import Path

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
    GraphAdapterUnavailableError,
    configured_graph_adapter,
    register_graph_adapter,
    resolve_graph_adapter,
)
from neo4j_port import (  # noqa: E402
    DEFAULT_NEO4J_URI,
    NEO4J_URI_ENV,
    NEO4J_URI_LEGACY_ENV,
    Neo4jGraphAdapter,
    register_neo4j_adapter,
)


# ---------------------------------------------------------------------------
# The fake driver: a tiny stand-in for the neo4j driver API surface the
# adapter uses (``driver.session(database=...)`` as a context manager,
# ``session.run(query, **params)`` yielding record mappings).
# ---------------------------------------------------------------------------


class FakeSession:
    def __init__(self, driver):
        self._driver = driver
        self.closed = False

    def run(self, query, **params):
        self._driver.calls.append((query, params))
        return iter(self._driver._respond(query, params))

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.closed = True
        return False


class FakeDriver:
    """Records every call and answers queries from a programmed responder."""

    def __init__(self, responder=None):
        self.calls = []
        self.sessions = []
        self.closed = False
        self._responder = responder or (lambda query, params: [])

    def session(self, database=None):
        self.sessions.append(database)
        return FakeSession(self)

    def close(self):
        self.closed = True

    def _respond(self, query, params):
        return self._responder(query, params)


@pytest.fixture
def registry_snapshot():
    """Every test starts from the shipped registry and never leaves changes."""
    snapshot = dict(graph_ports.GRAPH_ADAPTERS)
    try:
        yield
    finally:
        GRAPH_ADAPTERS.clear()
        GRAPH_ADAPTERS.update(snapshot)


def _shape(edges):
    """Each edge as a plain tuple, so equality checks read as the contract."""
    return [(edge.src_id, edge.dst_id, edge.kind, edge.weight) for edge in edges]


# ---------------------------------------------------------------------------
# Construction, lazy driver, registration.
# ---------------------------------------------------------------------------


def test_default_name_and_uri_resolution(monkeypatch):
    monkeypatch.delenv(NEO4J_URI_ENV, raising=False)
    adapter = Neo4jGraphAdapter()
    assert adapter.name == "neo4j"
    assert adapter.uri == DEFAULT_NEO4J_URI == "bolt://127.0.0.1:7687"

    monkeypatch.setenv(NEO4J_URI_ENV, "bolt://local-host:7687")
    assert Neo4jGraphAdapter().uri == "bolt://local-host:7687"
    # An explicit uri always wins over the environment.
    assert Neo4jGraphAdapter("bolt://other:7687").uri == "bolt://other:7687"


def test_rhizoma_uri_is_the_head_and_the_legacy_variable_still_works(monkeypatch):
    """``RHIZOMA_NEO4J_URI`` wins over ``JAI_CTX_NEO4J_URI`` (T1, S1); the
    legacy variable keeps resolving when the new head is absent (S4)."""
    monkeypatch.setenv(NEO4J_URI_ENV, "bolt://rhizoma:7687")
    monkeypatch.setenv(NEO4J_URI_LEGACY_ENV, "bolt://legacy:7687")
    assert Neo4jGraphAdapter().uri == "bolt://rhizoma:7687"

    monkeypatch.delenv(NEO4J_URI_ENV)
    assert Neo4jGraphAdapter().uri == "bolt://legacy:7687"
    assert NEO4J_URI_LEGACY_ENV == "JAI_CTX_NEO4J_URI"


def test_registration_is_lazy_and_resolves_from_env(registry_snapshot):
    driver = FakeDriver()
    adapter = register_neo4j_adapter(driver=driver)
    assert isinstance(adapter, Neo4jGraphAdapter)
    assert adapter.name == "neo4j"
    # Registration connected nothing and imported nothing.
    assert driver.calls == []
    assert "neo4j" not in sys.modules

    assert resolve_graph_adapter("neo4j") is adapter
    resolved = configured_graph_adapter({GRAPH_ADAPTER_ENV: "neo4j"})
    assert resolved is adapter


def test_driver_package_never_imported_with_injected_driver():
    def responder(query, params):
        if "min(length(p))" in query:
            return [{"key": "s:b", "hop": 1}]
        return [{"key": "s:b", "kind": "mentions", "weight": 0.9}]

    driver = FakeDriver(responder=responder)
    adapter = Neo4jGraphAdapter(driver=driver, database="graphs")
    adapter.add("a", "b", "mentions", weight=0.9)
    adapter.neighbours("a")
    adapter.traverse("a", depth=2, budget=5)
    # The real package was never imported and the session carried the database.
    assert "neo4j" not in sys.modules
    assert driver.sessions == ["graphs", "graphs", "graphs"]


# ---------------------------------------------------------------------------
# neighbours: ordering, weight, closed vocabulary, reciprocal dedupe.
# ---------------------------------------------------------------------------


def test_neighbours_ordering_weight_filter_and_reciprocal_dedupe():
    rows = [
        {"key": "s:c", "kind": "mentions", "weight": 0.6},
        {"key": "s:b", "kind": "mentions", "weight": 0.9},
        {"key": "s:b", "kind": "mentions", "weight": 0.7},  # reciprocal dup
        {"key": "s:a", "kind": "mentions", "weight": 1.0},  # self-loop
        {"key": "s:e", "kind": "mentions", "weight": 0.3},  # below threshold
        {"key": "s:d", "kind": "about_person", "weight": 0.5},
    ]
    driver = FakeDriver(responder=lambda query, params: rows)
    adapter = Neo4jGraphAdapter(driver=driver)

    edges = adapter.neighbours("a")
    # Ordered by (-weight, kind, encoded id); the reciprocal duplicate of b is
    # reported once at its highest weight; the self-loop and the sub-threshold
    # edge never appear.
    assert _shape(edges) == [
        ("a", "b", "mentions", 0.9),
        ("a", "c", "mentions", 0.6),
        ("a", "d", "about_person", 0.5),
    ]
    query, params = driver.calls[0]
    assert "MATCH (a:Node {key: $key})-[r]-(b:Node)" in query
    assert "r.kind IN $kinds" in query
    assert "coalesce(r.weight, 0.0) >= $min_weight" in query
    assert params["key"] == "s:a"
    assert params["kinds"] == list(RELATION_KINDS)
    assert params["min_weight"] == DEFAULT_MIN_WEIGHT

    # A raised threshold reaches the query and the rows below it are dropped.
    edges = adapter.neighbours("a", min_weight=0.8)
    assert _shape(edges) == [("a", "b", "mentions", 0.9)]
    assert driver.calls[-1][1]["min_weight"] == 0.8


# ---------------------------------------------------------------------------
# traverse: hop ordering, budget, depth, start exclusion, short-circuit.
# ---------------------------------------------------------------------------


def test_traverse_hop_order_budget_and_params():
    rows = [
        {"key": "s:b", "hop": 1},
        {"key": "s:a", "hop": 1},  # the start: must never be returned
        {"key": "s:d", "hop": 2},
        {"key": "s:c", "hop": 1},
    ]
    driver = FakeDriver(responder=lambda query, params: rows)
    adapter = Neo4jGraphAdapter(driver=driver)

    reached = adapter.traverse("a", depth=2, budget=5, min_weight=0.5)
    # Ordered by (hop, encoded id), the start excluded, every reached node kept.
    assert reached == ("b", "c", "d")
    query, params = driver.calls[0]
    assert "-[rels*1..2]-" in query
    assert "n.key <> $start" in query
    assert "ALL(r IN rels WHERE r.kind IN $kinds AND coalesce(r.weight, 0.0) >= $min_weight)" in query
    assert "WITH n, min(length(p)) AS hop" in query
    assert "ORDER BY hop, n.key" in query
    assert "LIMIT $budget" in query
    assert params["start"] == "s:a"
    assert params["kinds"] == list(RELATION_KINDS)
    assert params["min_weight"] == 0.5
    assert params["budget"] == 5

    # The budget cuts the ordered result.
    reached = adapter.traverse("a", depth=2, budget=2)
    assert reached == ("b", "c")
    assert driver.calls[-1][1]["budget"] == 2

    # A deeper walk widens the variable-length pattern.
    adapter.traverse("a", depth=3, budget=10)
    assert "-[rels*1..3]-" in driver.calls[-1][0]

    # The threshold reaches the query.
    adapter.traverse("a", depth=1, budget=5, min_weight=0.8)
    assert driver.calls[-1][1]["min_weight"] == 0.8


def test_traverse_never_returns_the_start_even_if_the_backend_sends_it():
    driver = FakeDriver(
        responder=lambda query, params: [
            {"key": "s:a", "hop": 1},
            {"key": "s:b", "hop": 1},
        ]
    )
    adapter = Neo4jGraphAdapter(driver=driver)
    assert adapter.traverse("a", depth=1, budget=10) == ("b",)


def test_traverse_short_circuits_without_touching_the_driver():
    driver = FakeDriver(responder=lambda query, params: pytest.fail("driver touched"))
    adapter = Neo4jGraphAdapter(driver=driver)
    for depth, budget in ((0, 5), (2, 0), (-1, 3), (3, -2), (0, 0)):
        assert adapter.traverse("a", depth=depth, budget=budget) == ()
    assert driver.calls == []


# ---------------------------------------------------------------------------
# add: validation before any query.
# ---------------------------------------------------------------------------


def test_add_validates_kind_weight_and_self_loop_before_any_query():
    driver = FakeDriver()
    adapter = Neo4jGraphAdapter(driver=driver)

    with pytest.raises(ValueError):
        adapter.add("a", "b", "not_a_kind")
    with pytest.raises(ValueError):
        adapter.add("a", "b", "mentions", weight=1.5)
    with pytest.raises(ValueError):
        adapter.add("a", "b", "mentions", weight=-0.1)
    with pytest.raises(TypeError):
        adapter.add("a", "b", "mentions", weight=True)
    with pytest.raises(TypeError):
        adapter.add("a", "b", "mentions", weight="0.9")
    with pytest.raises(ValueError):
        adapter.add("a", "a", "mentions")
    # Every rejected input left the backend untouched.
    assert driver.calls == []

    edge = adapter.add("a", "b", "mentions", weight=0.9)
    assert (edge.src_id, edge.dst_id, edge.kind, edge.weight) == ("a", "b", "mentions", 0.9)
    query, params = driver.calls[0]
    assert "MERGE (a:Node {key: $src})" in query
    assert "MERGE (b:Node {key: $dst})" in query
    assert "MERGE (a)-[r:REL {kind: $kind}]->(b)" in query
    assert params == {"src": "s:a", "dst": "s:b", "kind": "mentions", "weight": 0.9}


# ---------------------------------------------------------------------------
# close, missing driver, duplicate registration.
# ---------------------------------------------------------------------------


def test_close_releases_the_driver_and_refuses_further_use():
    driver = FakeDriver()
    adapter = Neo4jGraphAdapter(driver=driver)
    adapter.close()
    assert driver.closed is True
    # Idempotent, and a closed adapter no longer reaches the driver.
    adapter.close()
    with pytest.raises(RuntimeError):
        adapter.neighbours("a")


def test_missing_driver_raises_with_install_hint(monkeypatch):
    # Force ``import neo4j`` to fail deterministically, whatever the venv holds.
    monkeypatch.setitem(sys.modules, "neo4j", None)
    adapter = Neo4jGraphAdapter("bolt://127.0.0.1:7687")
    with pytest.raises(GraphAdapterUnavailableError) as excinfo:
        adapter.neighbours("a")
    message = str(excinfo.value)
    assert "pip install 'neo4j>=5,<6'" in message
    assert "bolt://127.0.0.1:7687" in message
    with pytest.raises(GraphAdapterUnavailableError):
        adapter.add("a", "b", "mentions")


def test_duplicate_registration_raises(registry_snapshot):
    first = register_neo4j_adapter(driver=FakeDriver())
    with pytest.raises(ValueError):
        register_neo4j_adapter(driver=FakeDriver())
    with pytest.raises(ValueError):
        register_graph_adapter("neo4j", Neo4jGraphAdapter(driver=FakeDriver()))
    # The first registration is untouched.
    assert resolve_graph_adapter("neo4j") is first


# ---------------------------------------------------------------------------
# Packaging: the module ships with the installed extension, dependency-free.
# ---------------------------------------------------------------------------


def test_packaging_ships_the_module_and_stays_dependency_free():
    data = tomllib.loads((REPO / "pyproject.toml").read_text(encoding="utf-8"))
    assert "neo4j_port" in data["tool"]["setuptools"]["py-modules"], (
        "the installed extension would omit neo4j_port even though the docs "
        "show a top-level import"
    )
    assert data["project"]["dependencies"] == []


# ---------------------------------------------------------------------------
# The pinned Cypher shape and the module boundaries.
# ---------------------------------------------------------------------------


def test_queries_use_the_pinned_shape_and_never_shortest_path():
    source = (REPO / "src" / "neo4j_port.py").read_text(encoding="utf-8")
    # ``shortestPath`` ignores the weight predicate when choosing the path.
    assert "shortestpath" not in source.lower()
    # The driver package is imported lazily, never at module import.
    assert "from neo4j import GraphDatabase" in source
    tree = ast.parse(source)
    top_level = set()
    for node in tree.body:
        if isinstance(node, ast.Import):
            top_level.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            top_level.add(node.module.split(".")[0])
    assert "neo4j" not in top_level
    # ``graph_ports.py`` stays free of this module: the opt-in is one-way.
    ports_source = (REPO / "src" / "graph_ports.py").read_text(encoding="utf-8")
    assert "neo4j_port" not in ports_source
    assert "neo4j" not in ports_source.lower()
