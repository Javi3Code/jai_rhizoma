"""Opt-in local Neo4j ``GraphPort`` adapter (T9 / S8).

A caller who wants their graph in a local Neo4j server opts in explicitly:
this module is never imported by ``graph_ports.py``, never registered by
default, and the registry ships no ``neo4j`` entry until
``register_neo4j_adapter`` is called. The ``neo4j`` Python package is imported
only inside the lazy connect helper, never at module import, so importing this
module pulls no driver into ``sys.modules`` and ``dependencies`` stays ``[]``.
When the package is missing, the first use raises
``GraphAdapterUnavailableError`` naming the install hint
``pip install 'neo4j>=5,<6'``.

The adapter answers ``neighbours`` and ``traverse`` with exactly the semantics
``src/graph_ports.py`` pins for every adapter: deterministic order, reciprocal
edges deduplicated at their highest weight, the closed relation vocabulary,
weights in ``[0.0, 1.0]``, and a cycle-safe bounded traversal that never
returns the start node and short-circuits on ``depth <= 0`` or ``budget <= 0``
without touching the driver. Validation and ordering reuse that module's
helpers, so the two backends cannot drift apart.

Storage shape: nodes are ``(:Node {key: <encoded id>, id: <original>})`` and
edges ``[:REL {kind, weight}]``. Reads are undirected variable-length patterns
filtered by ``WHERE r.kind IN $kinds AND coalesce(r.weight, 0.0) >= $min_weight``
and ordered by ``WITH n, min(length(p)) AS hop`` / ``ORDER BY hop, n.key`` /
``LIMIT $budget``. The shortest-path matcher is deliberately never used: it
ignores the weight predicate when choosing the path. The same traversal semantics —
weight filter during traversal, minimum hop, deterministic key order and budget —
were verified against a local server in a Docker spike (480 cells, 0 mismatches
against the stdlib adapters); this adapter adds the closed-kind filter and
sortable encoded keys.

Licence note (primary-verified): the Python driver package is
``Apache-2.0 AND Python-2.0``; the Neo4j server repository is GPLv3 with a
commercial-override clause. This repository is Apache 2.0-NC (SPDX
``LicenseRef-Apache-2.0-NC``) and vendors no Neo4j code:
the adapter is opt-in, carries no dependency, and whoever runs a local Neo4j
server carries the responsibility for its licence. Credentials are never read,
printed or stored from files: ``auth`` is supplied by the caller, or left to
the driver's own environment handling.
"""

from __future__ import annotations

import os
from typing import Any, Dict, Optional, Tuple

from graph_ports import (
    DEFAULT_MIN_WEIGHT,
    DEFAULT_WEIGHT,
    RELATION_KINDS,
    GraphAdapterUnavailableError,
    GraphEdge,
    _decode_id,
    _encode_id,
    _normalized_edges,
    _validate_kind,
    _validate_weight,
    register_graph_adapter,
)

__all__ = [
    "DEFAULT_NEO4J_URI",
    "NEO4J_URI_ENV",
    "NEO4J_URI_LEGACY_ENV",
    "Neo4jGraphAdapter",
    "register_neo4j_adapter",
]

NEO4J_URI_ENV = "RHIZOMA_NEO4J_URI"
NEO4J_URI_LEGACY_ENV = "JAI_CTX_NEO4J_URI"
DEFAULT_NEO4J_URI = "bolt://127.0.0.1:7687"

_INSTALL_HINT = "pip install 'neo4j>=5,<6'"

_NEIGHBOURS_QUERY = (
    "MATCH (a:Node {key: $key})-[r]-(b:Node) "
    "WHERE r.kind IN $kinds AND coalesce(r.weight, 0.0) >= $min_weight "
    "RETURN b.key AS key, r.kind AS kind, coalesce(r.weight, 0.0) AS weight"
)

_ADD_QUERY = (
    "MERGE (a:Node {key: $src}) ON CREATE SET a.id = $src "
    "MERGE (b:Node {key: $dst}) ON CREATE SET b.id = $dst "
    "MERGE (a)-[r:REL {kind: $kind}]->(b) "
    "SET r.weight = $weight"
)


def _traverse_query(depth: int) -> str:
    """The bounded walk for *depth* hops.

    The upper bound of a variable-length pattern cannot be a parameter, so the
    (validated, positive) depth is interpolated as an integer literal; every
    other value stays a parameter.
    """
    return (
        f"MATCH p = (a:Node {{key: $start}})-[rels*1..{int(depth)}]-(n:Node) "
        "WHERE n.key <> $start "
        "AND ALL(r IN rels WHERE r.kind IN $kinds "
        "AND coalesce(r.weight, 0.0) >= $min_weight) "
        "WITH n, min(length(p)) AS hop "
        "RETURN n.key AS key, hop "
        "ORDER BY hop, n.key "
        "LIMIT $budget"
    )


class Neo4jGraphAdapter:
    """A local Neo4j server behind the ``GraphPort`` boundary.

    Args:
        uri: Bolt URI. ``None`` reads ``RHIZOMA_NEO4J_URI``, then the legacy
            ``JAI_CTX_NEO4J_URI``, falling back to
            ``bolt://127.0.0.1:7687``.
        auth: Driver auth tuple, supplied by the caller. Never read from a
            file, never printed, never stored.
        database: Database the sessions run against; ``None`` uses the
            server's default.
        driver: An already-built driver object. Injecting it lets tests (and
            callers with their own pooling) avoid the real package entirely;
            the adapter then never imports ``neo4j``.
    """

    def __init__(
        self,
        uri: Optional[str] = None,
        *,
        auth: Optional[Any] = None,
        database: Optional[str] = None,
        driver: Optional[Any] = None,
    ) -> None:
        self.uri = (
            uri
            or os.environ.get(NEO4J_URI_ENV)
            or os.environ.get(NEO4J_URI_LEGACY_ENV)
            or DEFAULT_NEO4J_URI
        )
        self.auth = auth
        self.database = database
        self._injected_driver = driver
        self._owned_driver: Optional[Any] = None
        self._closed = False

    @property
    def name(self) -> str:
        return "neo4j"

    # -- connection -------------------------------------------------------

    def _driver(self) -> Any:
        if self._closed:
            raise RuntimeError("this Neo4j graph adapter is closed")
        if self._injected_driver is not None:
            return self._injected_driver
        if self._owned_driver is None:
            try:
                # Lazy on purpose: the only import of the driver package in
                # this module, reached only on first use without injection.
                from neo4j import GraphDatabase
            except ImportError as exc:
                raise GraphAdapterUnavailableError(
                    f"cannot use the neo4j graph adapter at {self.uri!r}: "
                    "the 'neo4j' Python driver is not installed; "
                    f"install it with: {_INSTALL_HINT}"
                ) from exc
            self._owned_driver = GraphDatabase.driver(self.uri, auth=self.auth)
        return self._owned_driver

    def _run(self, query: str, **params: Any) -> list:
        driver = self._driver()
        with driver.session(database=self.database) as session:
            return [dict(record) for record in session.run(query, **params)]

    # -- writes -----------------------------------------------------------

    def add(
        self,
        src_id: Any,
        dst_id: Any,
        kind: str,
        weight: float = DEFAULT_WEIGHT,
    ) -> GraphEdge:
        """Record one edge, validated before any query runs.

        Re-adding the same triple replaces its weight instead of duplicating
        the edge; a self-loop is refused, as everywhere in this port.
        """
        kind = _validate_kind(kind)
        weight = _validate_weight(weight)
        src_enc = _encode_id(src_id)
        dst_enc = _encode_id(dst_id)
        if src_enc == dst_enc:
            raise ValueError(
                "a relation from a node to itself can never be traversed"
            )
        self._run(
            _ADD_QUERY, src=src_enc, dst=dst_enc, kind=kind, weight=weight
        )
        return GraphEdge(
            src_id=src_id, dst_id=dst_id, kind=kind, weight=weight
        )

    # -- reads ------------------------------------------------------------

    def neighbours(
        self, node: Any, *, min_weight: float = DEFAULT_MIN_WEIGHT
    ) -> Tuple[GraphEdge, ...]:
        node_enc = _encode_id(node)
        threshold = float(min_weight)
        rows = self._run(
            _NEIGHBOURS_QUERY,
            key=node_enc,
            kinds=list(RELATION_KINDS),
            min_weight=threshold,
        )
        decoded = []
        for row in rows:
            weight = float(row["weight"])
            if weight < threshold:
                continue
            decoded.append(
                (_decode_id(str(row["key"])), str(row["kind"]), weight)
            )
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
        rows = self._run(
            _traverse_query(depth),
            start=start_enc,
            kinds=list(RELATION_KINDS),
            min_weight=float(min_weight),
            budget=int(budget),
        )
        # The query already orders by (hop, key) and cuts at the budget; the
        # walk re-applies both invariants here so a misbehaving backend can
        # never return the start, an unsorted or over-budget result.
        best: Dict[str, int] = {}
        for row in rows:
            key = str(row["key"])
            if key == start_enc:
                continue
            hop = int(row["hop"])
            if key not in best or hop < best[key]:
                best[key] = hop
        reached = sorted(best.items(), key=lambda item: (item[1], item[0]))
        return tuple(
            _decode_id(key) for key, _hop in reached[: int(budget)]
        )

    # -- lifecycle --------------------------------------------------------

    def close(self) -> None:
        """Release the driver, injected or owned, and refuse further use."""
        self._closed = True
        owned, self._owned_driver = self._owned_driver, None
        injected, self._injected_driver = self._injected_driver, None
        for driver in (owned, injected):
            if driver is None:
                continue
            try:
                driver.close()
            except Exception:  # a close that fails must not mask the caller
                pass


def register_neo4j_adapter(
    uri: Optional[str] = None,
    *,
    auth: Optional[Any] = None,
    database: Optional[str] = None,
    driver: Optional[Any] = None,
) -> Neo4jGraphAdapter:
    """Build the adapter and register it under ``"neo4j"``.

    Registration never connects and never imports the driver package: the
    driver is created lazily on first use, or injected by the caller. A
    duplicate registration raises ``ValueError`` from the shared registry.
    """
    adapter = Neo4jGraphAdapter(
        uri, auth=auth, database=database, driver=driver
    )
    register_graph_adapter("neo4j", adapter)
    return adapter
