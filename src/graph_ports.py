"""Pluggable graph port with stdlib adapters (T6 / S2, S6).

A graph port is a boundary, not a graph database. ``GraphPort`` names the two
reads a caller needs from any graph backend -- the adjacency of one node
(``neighbours``) and a bounded, cycle-safe multi-hop walk (``traverse``) -- and
the adapters shipped here answer them with the standard library only: a dict of
weighted edges (``InMemoryGraphAdapter``) and ``sqlite3`` with a recursive CTE
(``SqliteCTEAdapter``). No driver, no server, no network and no query language
beyond SQLite's own SQL; ``dependencies`` stays ``[]``. A future external
adapter -- whatever it is -- joins by exposing the same three members and
registering itself under its own name.

Compatibility note: the repository already has an injectable ``relationships``
slot on ``SmartRetrieval`` (``SmartRetrieval(relationships=None)``), consumed as
``relationships.expand(facts)`` (``src/smart_retrieval.py:772-777``).
``GraphPort`` formalises the read shape around that slot without importing
``src/memory_graph.py``, depending on its classes or changing a single one of
them: the existing one-hop ``expand`` contract of that module stays exactly as
it is and is neither extended nor altered by this file, and its §5.5 decision
remains one hop. Multi-hop ``traverse`` lives only in this port.
``ExpandPortAdapter`` is the opt-in bridge between the two: a plain object a
caller injects explicitly as ``relationships=``, never wired by default, whose
``expand(facts)`` delegates to ``port.traverse`` and returns the local
``PortExpansion`` twin of ``Expansion``. It takes no second hop unless the
caller asks for ``depth > 1``. ``adapt_relations`` wraps any object exposing
``relations(fact_id, ...)`` by duck typing alone -- a bound method, a plain
callable, or the existing sidecar -- with no class knowledge.

Rules this module pins:

* **One closed vocabulary.** ``RELATION_KINDS`` is the seven-name edge list the
  repository already uses; a name outside it raises before anything is stored,
  and weights live in ``[0.0, 1.0]``. Re-adding a triple replaces its weight
  instead of duplicating it, and a self-loop is refused.
* **Deterministic order.** ``neighbours`` sorts by ``(-weight, kind, id)`` and
  reports a reciprocal edge once at its highest weight; ``traverse`` sorts by
  ``(hop distance, id)``. The order is a fact of the data, never of insertion
  order, and both adapters answer identically.
* **Cycle-safe and bounded.** ``traverse`` never returns the start node, never
  repeats a node, terminates on cycles, treats ``depth <= 0`` or ``budget <= 0``
  as "nothing", and never returns more than ``budget`` nodes. The SQLite walk is
  a recursive CTE using ``UNION`` (not ``UNION ALL``) so cycles cannot loop.
* **Read-only reads never write.** ``SqliteCTEAdapter(read_only=True)`` opens the
  file with ``mode=ro``, and a missing file is an unavailable empty graph -- it
  is never created. A corrupt or foreign database degrades without raising into
  the caller; when a ``fallback`` adapter is supplied, the result set that the
  fallback can serve is never emptied.
* **Registry and env.** The registry holds ready adapter instances; a duplicate
  name raises ``ValueError`` rather than shadowing the shipped entry.
  ``configured_graph_adapter`` reads ``RHIZOMA_GRAPH_ADAPTER`` (legacy
  ``JAI_CTX_GRAPH_ADAPTER``) from an injectable
  mapping: blank, ``off`` and ``-`` mean "no graph" (``None``), and an unknown
  name raises a ``ValueError`` naming the known adapters so a typo cannot look
  like a working configuration.
* **One opt-in bridge.** ``ExpandPortAdapter`` is inert unless a caller injects
  it: it is never registered, never wired by default, and its default
  ``depth=1`` reproduces the one-hop neighbour set. A broken port degrades to an
  empty expansion instead of raising, so the caller's own result set is never
  emptied (§5.9).
"""

from __future__ import annotations

import inspect
import os
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, Mapping, Optional, Protocol, Tuple, runtime_checkable

__all__ = [
    "DEFAULT_MIN_WEIGHT",
    "DEFAULT_WEIGHT",
    "ExpandPortAdapter",
    "GRAPH_ADAPTERS",
    "GRAPH_ADAPTER_ENV",
    "GRAPH_ADAPTER_LEGACY_ENV",
    "GRAPH_DISABLE_VALUES",
    "GraphAdapterUnavailableError",
    "GraphEdge",
    "GraphPort",
    "GraphReadOnlyError",
    "InMemoryGraphAdapter",
    "PortExpansion",
    "PortRelation",
    "RELATION_KINDS",
    "RelationsGraphAdapter",
    "SqliteCTEAdapter",
    "adapt_relations",
    "configured_graph_adapter",
    "register_graph_adapter",
    "resolve_graph_adapter",
]

# The seven edge names of the repository's relation vocabulary, in the
# document's order. Duplicated locally on purpose: this module is standalone and
# imports no other module of the repository.
RELATION_KINDS: Tuple[str, ...] = (
    "mentions",
    "about_person",
    "in_project",
    "precedes",
    "supersedes",
    "contradicts",
    "consolidated_into",
)

DEFAULT_WEIGHT = 0.5
DEFAULT_MIN_WEIGHT = 0.5

GRAPH_ADAPTER_ENV = "RHIZOMA_GRAPH_ADAPTER"
GRAPH_ADAPTER_LEGACY_ENV = "JAI_CTX_GRAPH_ADAPTER"
GRAPH_DISABLE_VALUES = ("-", "off")

# Node ids are stored as sortable text so SQLite's ORDER BY and Python's sort
# produce the same order: ints keep numeric order before strings, and a string
# can never be read back as an int.
_INT_WIDTH = 20


class GraphReadOnlyError(RuntimeError):
    """A write was attempted against a graph opened read-only."""


class GraphAdapterUnavailableError(RuntimeError):
    """A graph backend cannot be opened: a write was attempted against an
    unavailable store, or an optional driver package is missing."""


@dataclass(frozen=True)
class GraphEdge:
    """One directed, weighted edge of a graph, as read from an adapter.

    ``neighbours(node)`` always orients an edge outward, so ``src_id`` is the
    node that was asked about and ``dst_id`` is the neighbour.
    """

    src_id: Any
    dst_id: Any
    kind: str
    weight: float = DEFAULT_WEIGHT


@runtime_checkable
class GraphPort(Protocol):
    """What a caller needs from a graph backend, and nothing more.

    Structural on purpose: an adapter living outside this module satisfies it by
    having these members, not by importing a base class. ``isinstance`` works on
    instances; ``issubclass`` does not.
    """

    @property
    def name(self) -> str:
        """The adapter's stable name."""

    def neighbours(
        self, node: Any, *, min_weight: float = DEFAULT_MIN_WEIGHT
    ) -> Tuple[GraphEdge, ...]:
        """The outward-oriented edges of *node* at or above *min_weight*."""

    def traverse(
        self,
        start: Any,
        *,
        depth: int,
        budget: int,
        min_weight: float = DEFAULT_MIN_WEIGHT,
    ) -> Tuple[Any, ...]:
        """Reached node ids within *depth* hops, at most *budget*, cycle-safe."""


def _validate_kind(kind: Any) -> str:
    if kind not in RELATION_KINDS:
        raise ValueError(
            f"unknown relation kind {kind!r}; expected one of "
            + ", ".join(RELATION_KINDS)
        )
    return kind


def _validate_weight(weight: Any) -> float:
    if isinstance(weight, bool) or not isinstance(weight, (int, float)):
        raise TypeError(
            f"relation weight must be a number, got {type(weight).__name__}"
        )
    if not 0.0 <= float(weight) <= 1.0:
        raise ValueError(f"relation weight {weight!r} is outside [0.0, 1.0]")
    return float(weight)


def _encode_id(value: Any) -> str:
    """One node id as sortable text.

    Strings are ``s:``-prefixed. Ints are ``i:``-prefixed, zero-padded and, when
    negative, digit-complemented so lexicographic order equals numeric order and
    ints sort before strings.
    """
    if isinstance(value, bool) or not isinstance(value, (int, str)):
        raise TypeError(
            f"node id must be an int or a str, got {type(value).__name__}"
        )
    if isinstance(value, str):
        return "s:" + value
    if value >= 0:
        return "i:1" + f"{value:0{_INT_WIDTH}d}"
    digits = f"{-value:0{_INT_WIDTH}d}"
    complement = "".join(str(9 - int(ch)) for ch in digits)
    return "i:0" + complement


def _decode_id(value: str) -> Any:
    """The id ``_encode_id`` encoded, with its original type."""
    if value.startswith("s:"):
        return value[2:]
    if value.startswith("i:1"):
        return int(value[3:])
    if value.startswith("i:0"):
        digits = "".join(str(9 - int(ch)) for ch in value[3:])
        return -int(digits)
    return value


def _edge_order(edge: GraphEdge) -> Tuple[Any, ...]:
    """The deterministic order of adjacency: heaviest first, then kind, then id."""
    return (-edge.weight, edge.kind, _encode_id(edge.dst_id))


def _normalized_edges(
    node: Any, rows: Iterable[Tuple[Any, str, float]]
) -> Tuple[GraphEdge, ...]:
    """Orient, deduplicate and order raw ``(neighbour, kind, weight)`` rows.

    A reciprocal edge for the same neighbour and kind is reported once, at its
    highest weight; a self-loop reaches nothing and is dropped.
    """
    best: Dict[Tuple[str, str], GraphEdge] = {}
    for other, kind, weight in rows:
        if other == node:
            continue
        key = (_encode_id(other), str(kind))
        current = best.get(key)
        if current is None or float(weight) > current.weight:
            best[key] = GraphEdge(
                src_id=node,
                dst_id=other,
                kind=str(kind),
                weight=float(weight),
            )
    return tuple(sorted(best.values(), key=_edge_order))


def _traverse_from(
    neighbours: Callable[..., Tuple[GraphEdge, ...]],
    start: Any,
    *,
    depth: int,
    budget: int,
    min_weight: float,
) -> Tuple[Any, ...]:
    """Breadth-first walk shared by the adapters with no SQL engine.

    Deterministic and cycle-safe: first discovery fixes a node's hop distance,
    a visited node is never entered again, the start is never returned, and the
    result is ordered by ``(hop distance, encoded id)`` and cut at *budget*.
    """
    if depth <= 0 or budget <= 0:
        return ()
    distances: Dict[Any, int] = {start: 0}
    frontier = [start]
    for hop in range(1, int(depth) + 1):
        next_frontier = []
        for node in frontier:
            for edge in neighbours(node, min_weight=min_weight):
                other = edge.dst_id
                if other in distances:
                    continue
                distances[other] = hop
                next_frontier.append(other)
        if not next_frontier:
            break
        frontier = next_frontier
    reached = [node for node in distances if node != start]
    reached.sort(key=lambda node: (distances[node], _encode_id(node)))
    return tuple(reached[: int(budget)])


class InMemoryGraphAdapter:
    """A dictionary of weighted edges: the stdlib reference adapter."""

    def __init__(self) -> None:
        # (encoded_src, encoded_dst, kind) -> weight; the key is the triple, so
        # re-adding it replaces the weight instead of duplicating the edge.
        self._edges: Dict[Tuple[str, str, str], float] = {}

    @property
    def name(self) -> str:
        return "memory"

    def add(
        self,
        src_id: Any,
        dst_id: Any,
        kind: str,
        weight: float = DEFAULT_WEIGHT,
    ) -> GraphEdge:
        """Record one edge, validated before anything is stored."""
        kind = _validate_kind(kind)
        weight = _validate_weight(weight)
        src_enc = _encode_id(src_id)
        dst_enc = _encode_id(dst_id)
        if src_enc == dst_enc:
            raise ValueError(
                "a relation from a node to itself can never be traversed"
            )
        self._edges[(src_enc, dst_enc, kind)] = weight
        return GraphEdge(
            src_id=src_id, dst_id=dst_id, kind=kind, weight=weight
        )

    def count(self) -> int:
        """How many edges the adapter holds."""
        return len(self._edges)

    def neighbours(
        self, node: Any, *, min_weight: float = DEFAULT_MIN_WEIGHT
    ) -> Tuple[GraphEdge, ...]:
        node_enc = _encode_id(node)
        threshold = float(min_weight)
        rows = []
        for (src_enc, dst_enc, kind), weight in self._edges.items():
            if weight < threshold:
                continue
            if src_enc == node_enc:
                rows.append((_decode_id(dst_enc), kind, weight))
            elif dst_enc == node_enc:
                rows.append((_decode_id(src_enc), kind, weight))
        return _normalized_edges(node, rows)

    def traverse(
        self,
        start: Any,
        *,
        depth: int,
        budget: int,
        min_weight: float = DEFAULT_MIN_WEIGHT,
    ) -> Tuple[Any, ...]:
        _encode_id(start)
        return _traverse_from(
            self.neighbours,
            start,
            depth=depth,
            budget=budget,
            min_weight=min_weight,
        )

    def close(self) -> None:
        """Nothing to release: kept so every adapter closes the same way."""


class SqliteCTEAdapter:
    """A ``sqlite3`` adjacency table answered by recursive CTEs.

    The adjacency table is ``graph_edges(src_id, dst_id, kind, weight)`` with
    ``(src_id, dst_id, kind)`` as its primary key. Reads are undirected (a row is
    reachable from both ends) and always issue through the ``UNION``-based
    recursive CTE for traversal, so a cycle terminates by construction.
    """

    def __init__(
        self,
        path: Optional[Any] = None,
        *,
        read_only: bool = False,
        fallback: Optional[GraphPort] = None,
    ) -> None:
        """
        Args:
            path: SQLite file to use. Omitted, the adapter is an in-memory graph.
            read_only: Open an existing file with ``mode=ro``. A missing file is
                then an unavailable empty graph and is never created.
            fallback: Adapter consulted when this backend is unavailable or
                damaged, so a result set it can serve is never emptied.
        """
        self.path: Optional[str] = str(path) if path is not None else None
        self.read_only = read_only
        self.fallback = fallback
        self.last_error: Optional[str] = None
        self._connection: Optional[sqlite3.Connection] = None
        self._available = False
        if self.read_only:
            self._open_read_only()
        else:
            self._open_writable()

    @property
    def name(self) -> str:
        return "sqlite"

    # -- opening ----------------------------------------------------------

    def _open_read_only(self) -> None:
        if self.path is None:
            self.last_error = "sqlite_graph_unavailable: read_only requires a file path"
            return
        target = Path(self.path)
        if not target.is_file():
            self.last_error = "sqlite_graph_unavailable: file does not exist"
            return
        connection: Optional[sqlite3.Connection] = None
        try:
            connection = sqlite3.connect(target.resolve().as_uri() + "?mode=ro", uri=True)
            found = connection.execute(
                "SELECT name FROM sqlite_master"
                " WHERE type = 'table' AND name = 'graph_edges'"
            ).fetchone()
        except (sqlite3.Error, OSError) as exc:
            self.last_error = (
                f"sqlite_graph_unavailable: {type(exc).__name__}: {exc}"
            )
            self._close_quietly(connection)
            return
        if not found:
            self.last_error = "sqlite_graph_unavailable: graph_edges table missing"
            self._close_quietly(connection)
            return
        self._connection = connection
        self._available = True

    def _open_writable(self) -> None:
        connection: Optional[sqlite3.Connection] = None
        try:
            if self.path is None:
                connection = sqlite3.connect(":memory:")
            else:
                target = Path(self.path)
                target.parent.mkdir(parents=True, exist_ok=True)
                connection = sqlite3.connect(str(target))
            for statement in _SCHEMA:
                connection.execute(statement)
            connection.commit()
        except (sqlite3.Error, OSError) as exc:
            self.last_error = (
                f"sqlite_graph_unavailable: {type(exc).__name__}: {exc}"
            )
            self._close_quietly(connection)
            return
        self._connection = connection
        self._available = True

    @staticmethod
    def _close_quietly(connection: Optional[sqlite3.Connection]) -> None:
        if connection is None:
            return
        try:
            connection.close()
        except sqlite3.Error:
            pass

    def _degrade(self, exc: Exception) -> None:
        self.last_error = f"sqlite_graph_unavailable: {type(exc).__name__}: {exc}"
        self._available = False

    def is_available(self) -> bool:
        """Whether there is a readable adjacency table behind this adapter."""
        return self._available and self._connection is not None

    # -- writes -----------------------------------------------------------

    def add(
        self,
        src_id: Any,
        dst_id: Any,
        kind: str,
        weight: float = DEFAULT_WEIGHT,
    ) -> GraphEdge:
        """Record one edge; refused read-only, validated before any SQL runs."""
        if self.read_only:
            raise GraphReadOnlyError(
                "this graph adapter was opened read-only; edges are recorded by "
                "the explicit curation step, not by a traversal"
            )
        kind = _validate_kind(kind)
        weight = _validate_weight(weight)
        src_enc = _encode_id(src_id)
        dst_enc = _encode_id(dst_id)
        if src_enc == dst_enc:
            raise ValueError(
                "a relation from a node to itself can never be traversed"
            )
        if self._connection is None or not self._available:
            raise GraphAdapterUnavailableError(
                f"graph adapter is unavailable: {self.last_error or 'no connection'}"
            )
        try:
            self._connection.execute(
                "INSERT OR REPLACE INTO graph_edges"
                " (src_id, dst_id, kind, weight) VALUES (?, ?, ?, ?)",
                (src_enc, dst_enc, kind, weight),
            )
            self._connection.commit()
        except sqlite3.Error as exc:
            self._degrade(exc)
            raise GraphAdapterUnavailableError(self.last_error) from exc
        return GraphEdge(
            src_id=src_id, dst_id=dst_id, kind=kind, weight=weight
        )

    def count(self) -> int:
        """How many edges the adjacency table holds."""
        if self._connection is None or not self._available:
            return 0
        try:
            row = self._connection.execute(
                "SELECT COUNT(*) FROM graph_edges"
            ).fetchone()
        except sqlite3.Error as exc:
            self._degrade(exc)
            return 0
        return int(row[0]) if row else 0

    # -- reads ------------------------------------------------------------

    def _fallback_neighbours(
        self, node: Any, min_weight: float
    ) -> Tuple[GraphEdge, ...]:
        if self.fallback is None:
            return ()
        return self.fallback.neighbours(node, min_weight=min_weight)

    def _fallback_traverse(
        self, start: Any, *, depth: int, budget: int, min_weight: float
    ) -> Tuple[Any, ...]:
        if self.fallback is None:
            return ()
        return self.fallback.traverse(
            start, depth=depth, budget=budget, min_weight=min_weight
        )

    def neighbours(
        self, node: Any, *, min_weight: float = DEFAULT_MIN_WEIGHT
    ) -> Tuple[GraphEdge, ...]:
        node_enc = _encode_id(node)
        if not self._available or self._connection is None:
            return self._fallback_neighbours(node, min_weight)
        threshold = float(min_weight)
        query = (
            "SELECT other_id, kind, weight FROM ("
            " SELECT dst_id AS other_id, kind, weight FROM graph_edges"
            " WHERE src_id = ? AND weight >= ?"
            " UNION"
            " SELECT src_id AS other_id, kind, weight FROM graph_edges"
            " WHERE dst_id = ? AND weight >= ?"
            ") WHERE other_id <> ?"
            " ORDER BY weight DESC, kind ASC, other_id ASC"
        )
        try:
            rows = self._connection.execute(
                query,
                (node_enc, threshold, node_enc, threshold, node_enc),
            ).fetchall()
        except sqlite3.Error as exc:
            self._degrade(exc)
            return self._fallback_neighbours(node, min_weight)
        decoded = [
            (_decode_id(row[0]), str(row[1]), float(row[2])) for row in rows
        ]
        return _normalized_edges(node, decoded)

    def traverse(
        self,
        start: Any,
        *,
        depth: int,
        budget: int,
        min_weight: float = DEFAULT_MIN_WEIGHT,
    ) -> Tuple[Any, ...]:
        start_enc = _encode_id(start)
        if depth <= 0 or budget <= 0:
            return ()
        if not self._available or self._connection is None:
            return self._fallback_traverse(
                start, depth=depth, budget=budget, min_weight=min_weight
            )
        query = (
            "WITH RECURSIVE"
            " adj(src_id, dst_id, weight) AS ("
            " SELECT src_id, dst_id, weight FROM graph_edges"
            " UNION"
            " SELECT dst_id, src_id, weight FROM graph_edges"
            " ),"
            " walk(node, depth) AS ("
            " SELECT ?, 0"
            " UNION"
            " SELECT adj.dst_id, walk.depth + 1"
            " FROM walk JOIN adj ON adj.src_id = walk.node"
            " WHERE walk.depth < ? AND adj.weight >= ?"
            " )"
            " SELECT node, MIN(depth) AS depth FROM walk"
            " WHERE depth > 0 AND node <> ?"
            " GROUP BY node"
            " ORDER BY MIN(depth) ASC, node ASC"
            " LIMIT ?"
        )
        try:
            rows = self._connection.execute(
                query,
                (start_enc, int(depth), float(min_weight), start_enc, int(budget)),
            ).fetchall()
        except sqlite3.Error as exc:
            self._degrade(exc)
            return self._fallback_traverse(
                start, depth=depth, budget=budget, min_weight=min_weight
            )
        return tuple(_decode_id(row[0]) for row in rows)

    def close(self) -> None:
        connection, self._connection = self._connection, None
        self._available = False
        if connection is None:
            return
        try:
            if not self.read_only:
                connection.commit()
        except sqlite3.Error:
            pass
        finally:
            try:
                connection.close()
            except sqlite3.Error:
                pass


_SCHEMA = (
    "CREATE TABLE IF NOT EXISTS graph_edges ("
    " src_id TEXT NOT NULL,"
    " dst_id TEXT NOT NULL,"
    " kind TEXT NOT NULL,"
    " weight REAL NOT NULL,"
    " PRIMARY KEY (src_id, dst_id, kind)"
    ")",
    "CREATE INDEX IF NOT EXISTS graph_edges_dst ON graph_edges(dst_id)",
)


# ---------------------------------------------------------------------------
# adapt_relations: duck typing over the existing relations() seam.
# ---------------------------------------------------------------------------


def _accepts_min_weight(func: Callable[..., Any]) -> bool:
    """Whether *func* declares ``min_weight`` (explicitly or via ``**kwargs``)."""
    try:
        parameters = inspect.signature(func).parameters
    except (TypeError, ValueError):
        return False
    for name, parameter in parameters.items():
        if name == "min_weight":
            return True
        if parameter.kind is inspect.Parameter.VAR_KEYWORD:
            return True
    return False


def _row_field(row: Any, name: str, default: Any = None) -> Any:
    """A field of a relation-like row, read as an attribute or a mapping key."""
    if isinstance(row, Mapping):
        return row.get(name, default)
    return getattr(row, name, default)


class RelationsGraphAdapter:
    """Wraps a duck-typed ``relations(fact_id, ...)`` callable as a ``GraphPort``.

    No class is imported and none is assumed: any object whose ``relations``
    method (or a bare callable) returns rows carrying ``src_id``, ``dst_id``,
    ``kind`` and ``weight`` is enough. Rows are oriented outward, filtered by
    ``min_weight`` here, deduplicated and ordered; traversal reuses the shared
    bounded breadth-first walk.
    """

    def __init__(self, relations_source: Any, *, name: str = "relations") -> None:
        if isinstance(relations_source, type):
            raise TypeError(
                "adapt_relations expects an object or callable, not a class"
            )
        relations = getattr(relations_source, "relations", None)
        if callable(relations):
            self._relations = relations
        elif callable(relations_source):
            self._relations = relations_source
        else:
            raise TypeError(
                "adapt_relations expects a callable or an object exposing a "
                "callable .relations(fact_id, ...) method"
            )
        self._name = str(name)
        self._pass_min_weight = _accepts_min_weight(self._relations)

    @property
    def name(self) -> str:
        return self._name

    def _rows_for(self, fact_id: Any, min_weight: float) -> Any:
        if self._pass_min_weight:
            return self._relations(fact_id, min_weight=min_weight)
        return self._relations(fact_id)

    def neighbours(
        self, node: Any, *, min_weight: float = DEFAULT_MIN_WEIGHT
    ) -> Tuple[GraphEdge, ...]:
        threshold = float(min_weight)
        collected = []
        for row in self._rows_for(node, threshold) or ():
            src = _row_field(row, "src_id")
            dst = _row_field(row, "dst_id")
            kind = _row_field(row, "kind")
            weight = _row_field(row, "weight", DEFAULT_WEIGHT)
            if src is None or dst is None or kind is None:
                continue
            try:
                numeric_weight = float(weight)
            except (TypeError, ValueError):
                continue
            if numeric_weight < threshold:
                continue
            if src == node and dst == node:
                continue
            if src == node:
                other = dst
            elif dst == node:
                other = src
            else:
                continue
            collected.append((other, str(kind), numeric_weight))
        return _normalized_edges(node, collected)

    def traverse(
        self,
        start: Any,
        *,
        depth: int,
        budget: int,
        min_weight: float = DEFAULT_MIN_WEIGHT,
    ) -> Tuple[Any, ...]:
        _encode_id(start)
        return _traverse_from(
            self.neighbours,
            start,
            depth=depth,
            budget=budget,
            min_weight=min_weight,
        )


def adapt_relations(relations_source: Any) -> RelationsGraphAdapter:
    """Wrap any duck-typed object exposing ``relations(fact_id, ...)``.

    The argument may be an object with a callable ``relations`` attribute or the
    callable itself (a bound method, a plain function). Nothing about the
    source's class is imported or assumed.
    """
    return RelationsGraphAdapter(relations_source)


# ---------------------------------------------------------------------------
# The registry and environment resolution.
# ---------------------------------------------------------------------------

# Ready instances. Both shipped adapters start empty and inert, touching no
# file and no service: ``memory`` is an empty in-memory graph and ``sqlite`` is
# an empty in-memory adjacency table. A caller needing its own persistent
# backend constructs it and registers that instance. No external graph database
# adapter is shipped here, and none may be registered under a shipped name
# without the explicit duplicate error.
GRAPH_ADAPTERS: Dict[str, GraphPort] = {
    "memory": InMemoryGraphAdapter(),
    "sqlite": SqliteCTEAdapter(),
}


def register_graph_adapter(name: str, adapter: Any) -> None:
    """Register an adapter instance under *name*. A duplicate name raises."""
    key = str(name or "").strip().lower()
    if not key:
        raise ValueError("a graph adapter needs a non-empty name")
    if key in GRAPH_ADAPTERS:
        raise ValueError(
            f"graph adapter {key!r} already exists; a registered adapter is "
            "never silently replaced"
        )
    if isinstance(adapter, type):
        raise ValueError(
            f"graph adapter {key!r} must be an instance, not a class"
        )
    if adapter is None or not str(getattr(adapter, "name", "") or "").strip():
        raise ValueError(
            f"graph adapter {key!r} must expose a non-empty name property"
        )
    if not callable(getattr(adapter, "neighbours", None)) or not callable(
        getattr(adapter, "traverse", None)
    ):
        raise ValueError(
            f"graph adapter {key!r} must expose callable neighbours and traverse"
        )
    GRAPH_ADAPTERS[key] = adapter


def resolve_graph_adapter(name: str) -> GraphPort:
    """The registered adapter for *name*, or a loud ``ValueError``."""
    key = str(name or "").strip().lower()
    if not key:
        raise ValueError("a graph adapter needs a non-empty name")
    if key not in GRAPH_ADAPTERS:
        known = ", ".join(sorted(GRAPH_ADAPTERS))
        raise ValueError(
            f"unknown graph adapter {key!r}; expected one of {known}"
        )
    return GRAPH_ADAPTERS[key]


def configured_graph_adapter(
    env: Optional[Mapping[str, str]] = None,
) -> Optional[GraphPort]:
    """The adapter ``RHIZOMA_GRAPH_ADAPTER`` (or the legacy
    ``JAI_CTX_GRAPH_ADAPTER``) names, or ``None``.

    Unset, blank, ``off`` and ``-`` mean "no graph adapter" and return ``None``.
    Any other value is normalised (case-insensitive, surrounding whitespace
    ignored) and resolved against the registry; an unknown name raises a
    ``ValueError`` naming the setting and the known adapters rather than
    quietly returning ``None``. ``env`` defaults to ``os.environ`` and is
    injectable for tests and callers.
    """
    source: Mapping[str, str] = os.environ if env is None else env
    value = str(source.get(GRAPH_ADAPTER_ENV) or "").strip()
    if not value:
        # Blank or absent at the head falls through to the legacy spelling
        # (S4); an explicit ``off``/``-`` at the head is an answer, not a gap.
        value = str(source.get(GRAPH_ADAPTER_LEGACY_ENV) or "").strip()
    if not value or value.lower() in GRAPH_DISABLE_VALUES:
        return None
    key = value.lower()
    if key not in GRAPH_ADAPTERS:
        known = ", ".join(sorted(GRAPH_ADAPTERS))
        raise ValueError(
            f"unknown graph adapter {key!r} in {GRAPH_ADAPTER_ENV}; "
            f"expected one of {known}"
        )
    return GRAPH_ADAPTERS[key]


# ---------------------------------------------------------------------------
# ExpandPortAdapter: the opt-in bridge to the one-hop relationships slot.
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PortRelation:
    """One node a port walk reached, shaped like the row ``expand`` reads.

    A ``GraphPort`` answers ``traverse`` with node ids and carries no edge kind
    or weight, so this twin carries the two ends and invents nothing: the
    ``relationships`` slot reads ``dst_id`` and counts candidates and additions.
    """

    src_id: Any
    dst_id: Any


@dataclass(frozen=True)
class PortExpansion:
    """The structural twin of ``Expansion``, defined locally.

    ``facts`` are the direct ids in the caller's rank order, ``candidates`` is
    every node the port walk read for them, and ``added`` is what the budget
    allowed, in the order it was allowed -- the same three field names and the
    same meaning as the one-hop expansion of ``src/memory_graph.py``, reachable
    without importing it.
    """

    facts: Tuple[Any, ...] = ()
    candidates: Tuple[PortRelation, ...] = ()
    added: Tuple[PortRelation, ...] = ()


class ExpandPortAdapter:
    """Opt-in bridge from a ``GraphPort`` to the ``relationships`` slot.

    ``SmartRetrieval(relationships=...)`` calls ``relationships.expand(facts)``
    and reads the returned expansion's ``facts``/``candidates``/``added``, each
    addition exposing ``dst_id``. This plain object satisfies that structural
    contract on top of ``port.traverse``: ``depth=1`` (the default) reproduces
    the one-hop semantics of §5.5, and ``depth > 1`` is an explicit caller
    choice, never a default. The adapter is never registered and never wired by
    default; a caller injects it as ``relationships=ExpandPortAdapter(port)``.
    """

    def __init__(
        self,
        port: Any,
        *,
        depth: int = 1,
        per_fact: int = 3,
        total_factor: int = 2,
        min_weight: float = 0.5,
    ) -> None:
        if isinstance(port, type):
            raise TypeError(
                "ExpandPortAdapter expects a port instance, not a class"
            )
        if port is None or not callable(getattr(port, "traverse", None)):
            raise TypeError(
                "ExpandPortAdapter expects an object exposing a callable "
                ".traverse(start, depth=..., budget=..., min_weight=...)"
            )
        self.port = port
        self.depth = int(depth)
        self.per_fact = int(per_fact)
        self.total_factor = int(total_factor)
        self.min_weight = float(min_weight)
        self.last_error: Optional[str] = None

    @property
    def name(self) -> str:
        port_name = str(getattr(self.port, "name", "") or "port")
        return f"expand:{port_name}"

    def expand(
        self,
        facts: Optional[Iterable[Any]],
        *,
        per_fact: Optional[int] = None,
        total_factor: Optional[int] = None,
        min_weight: Optional[float] = None,
        excluded: Optional[Iterable[Any]] = None,
    ) -> PortExpansion:
        """Walk *facts* through the port within the one-hop-style budget.

        The budget is ``total_factor * len(facts)`` overall and ``per_fact``
        per direct fact, with ``min_weight`` handed to ``traverse``. Direct
        facts, ``excluded`` ids and already-added targets never appear in
        ``added``; ``candidates`` keeps what was read. A port that raises
        degrades to the additions gathered so far (§5.9) and records
        ``last_error`` instead of raising into the caller.
        """
        self.last_error = None
        direct = tuple(dict.fromkeys(facts or ()))
        if not direct:
            return PortExpansion()
        limit_per_fact = self.per_fact if per_fact is None else int(per_fact)
        factor = self.total_factor if total_factor is None else int(total_factor)
        threshold = self.min_weight if min_weight is None else float(min_weight)
        budget = factor * len(direct)
        if limit_per_fact < 1 or budget < 1:
            return PortExpansion(facts=direct)

        seen = set(direct) | set(excluded or ())
        candidates: list = []
        added: list = []
        for fact in direct:
            # A read wide enough to see past every blocked id: a blocked id can
            # consume at most one slot of the walk's own budget.
            read_budget = limit_per_fact + len(seen)
            try:
                reached = tuple(
                    self.port.traverse(
                        fact,
                        depth=self.depth,
                        budget=read_budget,
                        min_weight=threshold,
                    )
                )
            except Exception as exc:  # a damaged port costs an expansion, never a query
                self.last_error = (
                    f"graph_port_expand_degraded: {type(exc).__name__}: {exc}"
                )
                continue
            taken = 0
            for node in reached:
                record = PortRelation(src_id=fact, dst_id=node)
                candidates.append(record)
                if node in seen or taken >= limit_per_fact or len(added) >= budget:
                    continue
                seen.add(node)
                added.append(record)
                taken += 1
        return PortExpansion(
            facts=direct, candidates=tuple(candidates), added=tuple(added)
        )
