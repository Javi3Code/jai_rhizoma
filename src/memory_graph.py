"""Lightweight memory relationship graph (T17 / P2-15).

Spec: ``odd/tasks/advanced-retrieval.md`` T17,
``docs/architecture-evolution/IMPROVEMENT_PROPOSALS.md`` backlog row P2-15 and
``docs/architecture-evolution/MEMORY_INTELLIGENCE.md`` §5.5 (kinds, vocabulary,
the ``relations`` table), with §5.8's rule that no result key may be added and
§5.9's rule that this layer never raises into a query.

The problem: ``find_related`` sees one ring of neighbours, so a memory that is
one relation away — the same person, the same project, the conclusion of a
decision — is invisible to it however close it is. The repair is a stdlib
sidecar of *lightweight relations* plus **one** budgeted expansion hop.

What it is not. No graph database, no ``networkx``, no embeddings, no model: the
storage is ``sqlite3`` from the standard library and the only query is "the
adjacency of these ids". ``dependencies`` stays ``[]``.

* **Two closed vocabularies.** ``ENTITY_KINDS`` is §5.5's seven kinds of thing
  (``person``, ``project``, ``experience``, ``event``, ``decision``,
  ``concept``, ``fact``): the label of *why* two memories are connected, not a
  node type. ``RELATION_KINDS`` is §5.7's seven edge names (``mentions``,
  ``about_person``, ``in_project``, ``precedes``, ``supersedes``,
  ``contradicts``, ``consolidated_into``). A name outside either list raises,
  like ``RELATED_REASONS``: an unqueryable value is a programming error, never a
  new reading.
* **One table, two indices.** ``relations(src_id, dst_id, kind, weight,
  valid_from, invalid_at)`` exactly as §5.5 draws it, indexed by ``src_id`` and
  by ``dst_id`` so an adjacency read is two indexed ``IN (...)`` queries rather
  than a scan. ``(src_id, dst_id, kind)`` is the primary key, so re-adding a
  triple replaces its weight instead of duplicating the edge; a fact related to
  itself is refused, because it can never expand into anything.
* **Adjacency is undirected for expansion, stored directed.** A relation is a
  statement about a pair, and half of §5.5's kinds (``about_person``,
  ``in_project``) have no meaningful direction. ``relations(fact_id)`` therefore
  answers from both ends, and ``neighbours()`` re-orients each row so ``src_id``
  is the fact that was asked about. A row whose two ends are both in the query
  reaches nothing and is dropped — which is what makes a cycle terminate.
* **One hop, strict budget.** ``expand(facts)`` reads the adjacency of the
  direct facts and nothing else: ``EXPANSION_PER_FACT`` (3) additions per fact
  and ``EXPANSION_TOTAL_FACTOR * len(facts)`` (2·top_k) in total, ``weight >=
  EXPANSION_MIN_WEIGHT`` (0.5). Facts are taken in the caller's rank order and
  neighbours highest-weight first, so the order is a fact of the data. A
  neighbour already in the direct set, or already added, is skipped — a cycle
  cannot duplicate or loop, and a second hop is impossible by construction
  because ``expand`` never reads the adjacency of what it added.
* **Deterministic ordering.** Every read is sorted by ``(-weight, kind,
  src_id, dst_id)``, so two graphs built in different insertion orders expand
  identically.
* **Read-only when it is only reading.** A sidecar that does not exist is an
  empty graph, not a created file: ``read_only=True`` answers "unavailable" and
  creates nothing, so a search can never write state (§5.9). Writing is the
  explicit curation step's job, and the write goes through ``sqlite3``'s own
  transaction, committed when ``add`` returns.
* **Opt-in.** ``SmartRetrieval(relationships=None)`` is the default and runs no
  expansion at all. The graph is read only when a ``MemoryGraph`` is injected, so
  a stale ``NAN_MEMORY_GRAPH_PATH`` in the environment changes nothing.

Deliberate limits, stated so they are not mistaken for coverage: relations are
*recorded*, never inferred here. Nothing in this module decides that two memories
are about the same person or that one precedes another — the deterministic rules
belong to the stages that already read content (``contradiction.decide`` for
``supersedes``/``contradicts``, §5.4 for ``consolidated_into``) and to the
curation step that owns the sidecar. An empty sidecar expands nothing, which is
the default state.
"""

import os
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from rhizoma.core.stores import CACHE_DISABLE_VALUES

__all__ = [
    "DEFAULT_MIN_WEIGHT",
    "DEFAULT_WEIGHT",
    "ENTITY_KINDS",
    "EXPANSION_MIN_WEIGHT",
    "EXPANSION_PER_FACT",
    "EXPANSION_TOTAL_FACTOR",
    "Expansion",
    "MEMORY_GRAPH_FILENAME",
    "MEMORY_GRAPH_VERSION",
    "MemoryGraph",
    "MemoryGraphReadOnlyError",
    "NAN_MEMORY_GRAPH_PATH",
    "RELATION_KINDS",
    "Relation",
    "resolve_memory_graph_path",
    "select_expansion",
    "validate_entity_kind",
    "validate_kind",
]

# The seven kinds of thing of §5.5, in the document's order. This is the label of
# why two memories are connected, so it names the justification of a relation and
# not the shape of a node.
ENTITY_KINDS: Tuple[str, ...] = (
    "person",
    "project",
    "experience",
    "event",
    "decision",
    "concept",
    "fact",
)

# §5.7's closed edge vocabulary, in the document's order (``RELATION_KINDS``).
# Each name justifies exactly one expansion, and none of them is inferred here.
RELATION_KINDS: Tuple[str, ...] = (
    "mentions",
    "about_person",
    "in_project",
    "precedes",
    "supersedes",
    "contradicts",
    "consolidated_into",
)

# §5.7's ``Relation.weight`` default, and the threshold §5.5 puts on the hop: a
# relation weaker than this is recorded and never expanded.
DEFAULT_WEIGHT = 0.5
DEFAULT_MIN_WEIGHT = 0.5
EXPANSION_MIN_WEIGHT = 0.5

# §5.5's budget for the one hop: at most three additions per direct fact and at
# most twice the direct set in total.
EXPANSION_PER_FACT = 3
EXPANSION_TOTAL_FACTOR = 2

# The sidecar is a cache sibling: one sqlite file next to the embeddings and the
# rerank scores, never a table in ``engram.db`` (that store is opened read-only).
MEMORY_GRAPH_FILENAME = "memory_graph.sqlite3"
NAN_MEMORY_GRAPH_PATH = "NAN_MEMORY_GRAPH_PATH"

# Bumping this version is how a future shape change refuses a file instead of
# misreading it. It lives in the payload table, so an old file stays readable as
# "not this shape" rather than as wrong neighbours.
MEMORY_GRAPH_VERSION = 1

_SCHEMA = (
    "CREATE TABLE IF NOT EXISTS relations ("
    " src_id TEXT NOT NULL,"
    " dst_id TEXT NOT NULL,"
    " kind TEXT NOT NULL,"
    " weight REAL NOT NULL,"
    " valid_from TEXT,"
    " invalid_at TEXT,"
    " PRIMARY KEY (src_id, dst_id, kind)"
    ")",
    "CREATE INDEX IF NOT EXISTS relations_src ON relations(src_id)",
    "CREATE INDEX IF NOT EXISTS relations_dst ON relations(dst_id)",
    "CREATE TABLE IF NOT EXISTS memory_graph_meta (key TEXT PRIMARY KEY, value TEXT)",
)

# The columns of one row, in the order every SELECT below reads them.
_COLUMNS = "src_id, dst_id, kind, weight, valid_from, invalid_at"


class MemoryGraphReadOnlyError(RuntimeError):
    """A write was attempted against the read-only sidecar a search opened."""


def validate_kind(kind: Any) -> str:
    """*kind* if it is a relation name from the closed list, else ``ValueError``."""
    if kind not in RELATION_KINDS:
        raise ValueError(
            f"unknown relation kind {kind!r}; expected one of "
            + ", ".join(RELATION_KINDS)
        )
    return kind


def validate_entity_kind(kind: Any) -> str:
    """*kind* if it is one of §5.5's seven kinds of thing, else ``ValueError``."""
    if kind not in ENTITY_KINDS:
        raise ValueError(
            f"unknown entity kind {kind!r}; expected one of "
            + ", ".join(ENTITY_KINDS)
        )
    return kind


def _encode_id(value: Any) -> str:
    """One id as the text the table stores.

    Ids are stored as text so any memory store can be a source, and the two
    encodings are exact: an ``int`` prints as itself, and a ``str`` is prefixed so
    ``"7"`` can never be read back as ``7``. Without that split a string id would
    silently become an integer on the way out and a caller's membership test would
    fail.
    """
    if isinstance(value, bool) or not isinstance(value, (int, str)):
        raise TypeError(
            f"relation endpoint must be an int or a str id, got {type(value).__name__}"
        )
    if isinstance(value, int):
        return f"i:{value}"
    return f"s:{value}"


def _decode_id(value: str) -> Any:
    """The id ``_encode_id`` encoded, with its original type."""
    if value.startswith("i:"):
        return int(value[2:])
    return value[2:] if value.startswith("s:") else value


def _sort_id(value: Any) -> Tuple[int, Any]:
    """A total order over the two id types, so sorting never compares them."""
    if isinstance(value, int) and not isinstance(value, bool):
        return (0, value)
    return (1, str(value))


@dataclass(frozen=True)
class Relation:
    """One edge of §5.5, exactly the six columns of the ``relations`` table.

    ``weight`` is the only number the hop reads; ``valid_from``/``invalid_at``
    are the pair's validity window, carried through untouched so a sidecar edit
    and a re-read cannot disagree about when a relation held.
    """

    src_id: Any
    dst_id: Any
    kind: str
    weight: float = DEFAULT_WEIGHT
    valid_from: Optional[str] = None
    invalid_at: Optional[str] = None


@dataclass(frozen=True)
class Expansion:
    """One hop, with the work it did, as data.

    ``facts`` are the direct ids in the caller's rank order, ``candidates`` is
    every relation read for them, and ``added`` is what the budget allowed, in
    the order it was allowed. The three are separate so a caller can log the
    budget it consumed instead of inferring it: ``len(candidates)`` is the read,
    ``len(added)`` the additions, and ``len(candidates) - len(added)`` is what the
    budget or the pool refused.
    """

    facts: Tuple[Any, ...] = ()
    candidates: Tuple[Relation, ...] = ()
    added: Tuple[Relation, ...] = ()


def _order_key(relation: Relation) -> Tuple[Any, ...]:
    """The deterministic total order of a read: heaviest first, then kind, then ids."""
    return (
        -relation.weight,
        relation.kind,
        _sort_id(relation.src_id),
        _sort_id(relation.dst_id),
    )


def _expand_user(value: str) -> str:
    """Expand a leading ``~``/``~user`` in a path to the user's home.

    The same rule ``stores._expand_user`` applies to the cache paths (cfead41):
    a literal ``~`` handed to ``Path(...)``/``open`` is a directory *name*, so
    an explicit ``NAN_MEMORY_GRAPH_PATH`` of ``~/…`` would create a ``./~/``
    tree under the cwd instead of writing under ``$HOME``. Nothing else changes
    -- ``expanduser`` only rewrites a leading ``~``, so blank/unset,
    ``-``/``off``, precedence and relative/absolute non-tilde paths keep their
    documented meanings.
    """
    return os.path.expanduser(value)


def resolve_memory_graph_path(
    env: Optional[Mapping[str, str]] = None,
    embedding_cache_path: Optional[Any] = None,
) -> Optional[str]:
    """Turn ``NAN_MEMORY_GRAPH_PATH`` into the sidecar path, cache-style.

    explicit path  -> that path, with a leading ``~`` expanded (see ``_expand_user``)
    "-" or "off"   -> None: no sidecar is read
    unset / blank  -> beside the embedding cache, when there is one on disk
                      (``~/.engram/smart-retrieval/memory_graph.sqlite3`` by
                      default); the library default is an in-memory graph, and a
                      library must not read a surprise file. The sibling
                      derivation expands as well, so a ``~`` embedding path
                      still yields an expanded sibling.
    """
    source: Mapping[str, str] = os.environ if env is None else env
    value = (source.get(NAN_MEMORY_GRAPH_PATH) or "").strip()
    if value.lower() in CACHE_DISABLE_VALUES:
        return None
    if value:
        return _expand_user(value)
    if not embedding_cache_path:
        return None
    return str(
        Path(_expand_user(str(embedding_cache_path))).with_name(MEMORY_GRAPH_FILENAME)
    )


def select_expansion(
    relations: Optional[Iterable[Relation]],
    facts: Optional[Iterable[Any]],
    *,
    per_fact: int = EXPANSION_PER_FACT,
    total: Optional[int] = None,
    min_weight: float = EXPANSION_MIN_WEIGHT,
    excluded: Optional[Iterable[Any]] = None,
) -> List[Relation]:
    """The additions one hop may take, as a pure function of its adjacency.

    Order of the budget is part of the contract: the direct facts are visited in
    the caller's rank order, each fact's neighbours are already ordered
    heaviest-first, ``per_fact`` bounds the additions of one fact and ``total``
    (default ``EXPANSION_TOTAL_FACTOR * len(facts)``) the whole hop. ``excluded``
    is how a caller names ids that are not expandable targets — the neighbour that
    is not in the pool — and always includes the direct facts themselves.
    """
    direct = list(dict.fromkeys(facts or ()))
    if not direct:
        return []
    if per_fact < 1:
        return []
    budget = EXPANSION_TOTAL_FACTOR * len(direct) if total is None else int(total)
    if budget < 1:
        return []

    seen = set(direct) | set(excluded or ())
    buckets: Dict[Any, List[Relation]] = {}
    for relation in relations or ():
        if relation.weight < min_weight:
            continue
        buckets.setdefault(relation.src_id, []).append(relation)

    added: List[Relation] = []
    for fact in direct:
        taken = 0
        for relation in buckets.get(fact, ()):
            if taken >= per_fact or len(added) >= budget:
                break
            if relation.dst_id in seen:
                continue
            seen.add(relation.dst_id)
            added.append(relation)
            taken += 1
        if len(added) >= budget:
            break
    return added


class MemoryGraph:
    """The sidecar: one sqlite file of relations, read one hop at a time.

    The interface a retriever depends on is ``expand(facts)``. Everything else —
    ``add``, ``relations``, ``neighbours``, ``count`` — is the curation and test
    side of the same object.
    """

    def __init__(
        self,
        path: Optional[Any] = None,
        *,
        read_only: bool = False,
        env: Optional[Mapping[str, str]] = None,
        embedding_cache_path: Optional[Any] = None,
    ):
        """
        Args:
            path: Sidecar to open. Omitted, it is resolved from
                ``NAN_MEMORY_GRAPH_PATH`` and, unset, from the embedding cache's
                directory — in memory when there is no cache on disk.
            read_only: Open the existing file for reading only. A missing file is
                then an empty, unavailable graph and is never created, which is
                what keeps a search from writing state.
            env: Environment mapping to read the setting from. Defaults to
                ``os.environ``; tests pass their own.
            embedding_cache_path: The embedding cache this sidecar sits beside.
        """
        resolved = (
            resolve_memory_graph_path(env, embedding_cache_path) if path is None else path
        )
        self.path: Optional[str] = str(resolved) if resolved else None
        self.read_only = read_only
        self._connection: Optional[sqlite3.Connection] = None
        self._available = True
        # How many adjacency reads this graph has served. One per ``expand`` is
        # the rule, and a counter is the only way to observe it from outside.
        self.reads = 0

        if self.read_only and self.path is not None and not Path(self.path).is_file():
            # Not an error: an unconfigured graph is how the feature stays inert.
            self._available = False
            return

        if self.path is None:
            self._connection = sqlite3.connect(":memory:")
        elif self.read_only:
            target = Path(self.path).resolve()
            self._connection = sqlite3.connect(
                f"file:{target}?mode=ro", uri=True
            )
        else:
            target = Path(self.path)
            target.parent.mkdir(parents=True, exist_ok=True)
            self._connection = sqlite3.connect(str(target))

        if self.read_only:
            self._available = self._has_table()
        else:
            for statement in _SCHEMA:
                self._connection.execute(statement)
            self._connection.execute(
                "INSERT OR REPLACE INTO memory_graph_meta (key, value) VALUES ('version', ?)",
                (str(MEMORY_GRAPH_VERSION),),
            )
            self._connection.commit()

    # -- storage ----------------------------------------------------------

    def _has_table(self) -> bool:
        """Whether the opened file carries the documented table and version."""
        if self._connection is None:
            return False
        try:
            rows = self._connection.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table'"
            ).fetchall()
        except sqlite3.Error:
            return False
        names = {row[0] for row in rows}
        if "relations" not in names:
            return False
        if "memory_graph_meta" not in names:
            return False
        try:
            found = self._connection.execute(
                "SELECT value FROM memory_graph_meta WHERE key = 'version'"
            ).fetchone()
        except sqlite3.Error:
            return False
        return bool(found) and str(found[0]) == str(MEMORY_GRAPH_VERSION)

    def add(
        self,
        src_id: Any,
        dst_id: Any,
        kind: str,
        weight: float = DEFAULT_WEIGHT,
        valid_from: Optional[str] = None,
        invalid_at: Optional[str] = None,
    ) -> Relation:
        """Record one relation, replacing the triple's weight if it already exists.

        This is the curation step's verb, never a search's: ``find_related`` only
        ever reads. The name and the weight are validated before anything is
        written, so a bad value cannot leave a row behind.
        """
        if self.read_only:
            raise MemoryGraphReadOnlyError(
                "this MemoryGraph was opened read-only; relations are recorded by "
                "the explicit curation step, not by a search"
            )
        validate_kind(kind)
        if not isinstance(weight, (int, float)) or isinstance(weight, bool):
            raise TypeError(f"relation weight must be a number, got {type(weight).__name__}")
        if not 0.0 <= float(weight) <= 1.0:
            raise ValueError(f"relation weight {weight!r} is outside [0.0, 1.0]")
        if src_id == dst_id:
            raise ValueError(
                "a relation from a fact to itself can never expand into anything"
            )

        relation = Relation(
            src_id=src_id,
            dst_id=dst_id,
            kind=kind,
            weight=float(weight),
            valid_from=valid_from,
            invalid_at=invalid_at,
        )
        assert self._connection is not None
        self._connection.execute(
            "INSERT OR REPLACE INTO relations"
            f" ({_COLUMNS}) VALUES (?, ?, ?, ?, ?, ?)",
            (
                _encode_id(src_id),
                _encode_id(dst_id),
                kind,
                float(weight),
                valid_from,
                invalid_at,
            ),
        )
        self._connection.commit()
        return relation

    def _rows_for(self, fact_ids: Sequence[Any], min_weight: float) -> List[Relation]:
        """Every stored row touching *fact_ids*, in the deterministic order."""
        wanted = list(dict.fromkeys(fact_ids))
        if not wanted or self._connection is None or not self._available:
            return []
        placeholders = ", ".join("?" for _ in wanted)
        encoded = [_encode_id(value) for value in wanted]
        rows: List[Relation] = []
        try:
            for column in ("src_id", "dst_id"):
                cursor = self._connection.execute(
                    f"SELECT {_COLUMNS} FROM relations"
                    f" WHERE {column} IN ({placeholders}) AND weight >= ?",
                    (*encoded, float(min_weight)),
                )
                rows.extend(self._to_relation(row) for row in cursor.fetchall())
        except sqlite3.Error:
            # A damaged sidecar costs an expansion, never a search (§5.9).
            self._available = False
            return []
        self.reads += 1
        return sorted(rows, key=_order_key)

    @staticmethod
    def _to_relation(row: Sequence[Any]) -> Relation:
        return Relation(
            src_id=_decode_id(row[0]),
            dst_id=_decode_id(row[1]),
            kind=row[2],
            weight=float(row[3]),
            valid_from=row[4],
            invalid_at=row[5],
        )

    # -- reads ------------------------------------------------------------

    def relations(self, fact_id: Any, *, min_weight: float = DEFAULT_MIN_WEIGHT) -> Tuple[Relation, ...]:
        """§5.7's ``relations(fact_id)``: every row touching the fact, as stored."""
        return tuple(self._rows_for([fact_id], min_weight))

    def neighbours(
        self, fact_ids: Optional[Iterable[Any]], *, min_weight: float = EXPANSION_MIN_WEIGHT
    ) -> List[Relation]:
        """The adjacency of *fact_ids*, oriented so ``src_id`` is the fact asked about.

        A row whose two ends are both in the query reaches nothing, and a relation
        stored in both directions (a cycle) is reported once: both are what stop a
        cycle from duplicating results.
        """
        wanted = list(dict.fromkeys(fact_ids or ()))
        if not wanted:
            return []
        wanted_set = set(wanted)
        oriented: List[Relation] = []
        seen = set()
        for row in self._rows_for(wanted, min_weight):
            src_inside, dst_inside = row.src_id in wanted_set, row.dst_id in wanted_set
            if src_inside and dst_inside:
                continue
            if dst_inside:
                row = Relation(
                    src_id=row.dst_id,
                    dst_id=row.src_id,
                    kind=row.kind,
                    weight=row.weight,
                    valid_from=row.valid_from,
                    invalid_at=row.invalid_at,
                )
            key = (row.src_id, row.dst_id, row.kind)
            if key in seen:
                continue
            seen.add(key)
            oriented.append(row)
        return sorted(oriented, key=_order_key)

    def expand(
        self,
        facts: Optional[Iterable[Any]],
        *,
        per_fact: int = EXPANSION_PER_FACT,
        total_factor: int = EXPANSION_TOTAL_FACTOR,
        min_weight: float = EXPANSION_MIN_WEIGHT,
        excluded: Optional[Iterable[Any]] = None,
    ) -> Expansion:
        """One hop from the direct facts, budgeted by §5.5.

        Reads the adjacency of *facts* and of nothing else, so a second hop is
        impossible by construction. *excluded* names ids that are not expandable
        targets — a neighbour missing from the caller's pool — and never widens
        what is read.
        """
        direct = tuple(dict.fromkeys(facts or ()))
        if not direct:
            return Expansion()
        candidates = self.neighbours(direct, min_weight=min_weight)
        added = select_expansion(
            candidates,
            direct,
            per_fact=per_fact,
            total=total_factor * len(direct),
            min_weight=min_weight,
            excluded=excluded,
        )
        return Expansion(facts=direct, candidates=tuple(candidates), added=tuple(added))

    def count(self) -> int:
        """How many relations the sidecar holds."""
        if self._connection is None or not self._available:
            return 0
        try:
            row = self._connection.execute("SELECT COUNT(*) FROM relations").fetchone()
        except sqlite3.Error:
            return 0
        return int(row[0]) if row else 0

    def is_available(self) -> bool:
        """Whether there is a readable sidecar behind this object."""
        return self._available and self._connection is not None

    def close(self) -> None:
        """Close the connection, committing anything a writer left open."""
        if self._connection is None:
            return
        try:
            if not self.read_only:
                self._connection.commit()
        finally:
            self._connection.close()
            self._connection = None
            self._available = False

    def name(self) -> str:
        """The effective configuration, so a run states what it read."""
        return f"MemoryGraph(path={self.path!r}, read_only={self.read_only})"
