"""Opt-in local persistence piece: an opt-in local ``MemoryPort`` store (E9, S18).

Spec: ``odd/tasks/product-evolution.md`` E9 (S18, S15, S23(e), S7) -- Rhizoma
can offer its own opt-in local persistence adapter shaped as the shipped
structural ``MemoryPort`` (``memory_stack.py``), with the standard library as
the entire dependency list. Engram stays the system of record for every
non-opting host: this module is inert by default -- importing it registers
nothing in ``memory_stack.ADAPTERS``, opens nothing, writes nothing -- and a
host opts in explicitly:

    import local_store, memory_stack
    store = local_store.LocalStore("~/.local/share/rhizoma/store.sqlite3")
    memory_stack.register_adapter("local", store)   # explicit, loud, opt-in

``LocalStore`` satisfies the port structurally -- ``name``, ``read(key) ->
tuple[Observation, ...]`` and ``write(items) -> int`` -- with no base class,
exactly like the shipped functional adapters, so it is interchangeable with
any other port and ``memory_stack.register_adapter`` accepts it unchanged.

Storage: one ``sqlite3`` database at the explicit path the caller gives
(``LocalStore(path)``), created on the first non-empty write (create-on-write:
constructing on a missing path, or writing an empty batch, creates nothing).
The schema version lives in ``PRAGMA user_version`` and this build reads
version ``SCHEMA_VERSION`` (1); opening a file with any other version -- an
unknown or newer one, including a file this store did not write (version 0) --
raises ``ValueError`` with the exact message
``"local store file <path!r> has unsupported version <version!r>; this build
reads version 1"`` -- the shipped "refuse unknown versions loudly" convention
(``memory_stack.EpisodicMemoryAdapter`` and the sidecar version registry).
Every connection sets the documented pragmas ``journal_mode=WAL`` and
``foreign_keys=ON``. This module never calls ``enable_load_extension``:
sqlite-vec stays rejected as a dependency (S23(e)).

Derived TAG facets (perf-040 S3): alongside ``observations`` the store keeps
a derived table ``tags(tag, key)`` -- one row per canonical tag slug and key,
with an index on ``tag`` -- populated and kept in sync on every observation
write/update/delete in the same transaction, plus an in-memory inverted index
(``keys_for_tags`` / ``tag_index``) for the standalone candidate path. It is
derived data, rebuildable from the ``observations`` ``tags`` column at any
time (a legacy store is backfilled on the first writable open, and a
read-only open of a legacy store answers through the rebuild fallback), so it
never carries the schema version and the observation bytes stay untouched.

Record shape and column mapping (``observations`` table), compatible with the
shipped observation row shape (``memory_stack._observation_to_row``):

===============  ===================================================================
column           meaning
===============  ===================================================================
``key``          the port's read key -- ``observation.id`` (PRIMARY KEY)
``id``           the observation id (always equal to ``key``)
``title``        ``Observation.title``
``content``      ``Observation.content``
``source``       ``Observation.source``
``tags``         canonical JSON list of ``Observation.tags``
``valid_from``   ``Observation.valid_from`` (``NULL`` when absent)
``salience``     ``Observation.salience`` (REAL)
``valence``      ``Observation.valence`` (REAL)
``metadata``     canonical JSON of the record's provenance extras: for a
                 mapping item, every key beyond the shipped record fields and
                 ``vector``; ``{}`` (the canonical empty object) for an
                 ``Observation`` item. Sorted keys, compact separators, so
                 identical metadata always produces identical bytes.
``vector``       the optional float32 blob (below) or ``NULL``
``created_at``   ISO instant from the injectable clock at first insert; an
                 idempotent update preserves it
``updated_at``   ISO instant from the injectable clock of the last write
===============  ===================================================================

Items: a ``memory_stack.Observation`` (carries no vector; ``vector`` stores
``NULL``) or a mapping with the shipped record fields -- validated exactly
like ``memory_manager`` validates a record (non-empty ``id`` and ``content``,
``title`` defaults to the id, ``tags`` a list/tuple, ``valid_from`` a string
or ``None``, ``salience``/``valence`` through ``memory_stack._validate_affective``,
the one interpretation of the ranges) -- plus an optional ``vector`` key.
Every item is validated before the first write, so a rejected batch touches
nothing (all-or-nothing), and input items are never mutated.

Idempotent write: writing an item whose key already exists updates the row in
place deterministically -- ``created_at`` preserved, ``updated_at`` from the
injectable clock -- and ``write`` returns the accepted count exactly like the
shipped adapters (the batch size; an empty batch writes nothing and creates
nothing). ``read(key)`` returns a tuple (zero or one observation). Duplicate
keys inside one batch are refused loudly.

Vector column (S23(e)): an item's ``vector`` must be a non-empty list/tuple of
real numbers (bools refused). It is stored as a compact ``struct`` blob --
``struct.pack("<" + "f" * n, *values)``, IEEE 754 float32, little-endian --
rather than JSON text, round-trips exact to float32 precision through
``vector(key)``, and is ``NULL`` when the record carries none. The blob is 4
bytes per dimension, smaller than the JSON encoding of the same vector.

Opt-in storage formats (perf-040 S2): ``LocalStore(path, quantize_vectors=True)``
stores the ``vector`` blob as an int8 quantization -- one scale factor per
vector (largest magnitude / 127), signed bytes on the grid, dequantized on
read, worst-case error half a grid step -- and ``compress_content=True`` stores
``content`` as a magic-prefixed zlib blob. Either flag stamps the store at
``OPTIMIZED_SCHEMA_VERSION`` (2) in ``PRAGMA user_version``; rows carry
per-row markers (a one-byte vector tag, the content magic) so a version-2 store
reads with default flags too. A version-1 store opened by an
optimization-enabled store migrates in place on a writable open (same
transaction as the version bump); an unknown version still refuses loudly.
With both flags off -- the default -- the store stays at ``SCHEMA_VERSION``
(1) with the exact historical bytes and behavior.

Maintenance, mirroring the shipped maintenance surfaces' conventions:
``stats()`` reports counts, file size, schema version and pragmas as data;
``verify()`` runs the SQLite integrity check plus row-count consistency
(``key`` vs ``id``, damaged vector blobs) and returns a structured report --
a damaged store is never silently valid; ``compact()`` runs ``VACUUM`` and
then checkpoints the WAL (``TRUNCATE``), so the WAL ends folded away and at
zero bytes; ``backup(path)`` copies through the sqlite3 backup API (temp
sibling plus ``os.replace``), never mutates the source and returns the
destination path; ``restore(path)`` is its counterpart (S3, the standalone
LocalStore backup/restore path): it validates the backup file first -- it
must exist, be a readable sqlite database, carry ``SCHEMA_VERSION`` in
``PRAGMA user_version`` (an unknown or older version refuses loudly, the
shipped convention), hold the ``observations`` table and pass ``PRAGMA
integrity_check`` -- and only then replaces the store contents atomically
(temp sibling in the store directory plus ``os.replace``), dropping the stale
WAL/SHM siblings of the old contents; ``reset()`` is the destructive purge of
the derived rows
and happens only with the explicit ``confirm=True``
(``RESET_REFUSAL_MESSAGE`` otherwise), keeping the schema; ``delete(key)`` is
the per-key counterpart (S2, the remember-undo primitive): it removes the
row(s) stored under one key, a missing key is a safe no-op and never raises,
a missing store file creates nothing, and it goes through the same writable
connection and version gate as every other mutator. All of them raise
nothing on a healthy store and return deterministic structures; the read-only
operations never write.

The clock is injectable (any zero-argument callable returning POSIX seconds,
``time.time`` by default) and stamps ``created_at``/``updated_at`` as ISO 8601
UTC, so tests pin time without touching the process. Stdlib only;
``dependencies = []`` stays.
"""

from __future__ import annotations

import json
import os
import sqlite3
import struct
import time
import zlib
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Set, Tuple, Union

from rhizoma.core.candidate_store import normalize_tag_slug
from rhizoma.memory.memory_stack import Observation, _validate_affective

__all__ = [
    "CONTENT_COMPRESSION_MAGIC",
    "DEFAULT_NAME",
    "OPTIMIZED_SCHEMA_VERSION",
    "RESET_REFUSAL_MESSAGE",
    "SCHEMA_VERSION",
    "SUPPORTED_SCHEMA_VERSIONS",
    "TABLE_NAME",
    "TAGS_TABLE_NAME",
    "VECTOR_FORMAT_FLOAT32",
    "VECTOR_FORMAT_INT8",
    "LocalStore",
    "LocalStoreCompactReport",
    "LocalStoreDeleteReport",
    "LocalStoreResetReport",
    "LocalStoreRestoreReport",
    "LocalStoreStats",
    "LocalStoreVerifyReport",
]

# The one documented schema version of this store. Tracked in
# ``PRAGMA user_version``; any other stored version refuses loudly.
SCHEMA_VERSION: int = 1

# The optimized storage format (perf-040 S2): the same table, but rows carry
# per-row format markers -- a one-byte tag on the ``vector`` blob (0 = the
# historical float32 payload, 1 = int8 quantization with its per-vector
# scale) and a magic prefix on compressed ``content``. A store is only stamped
# with this version when an optimization flag is on, so the default store
# stays at ``SCHEMA_VERSION`` with byte-identical rows; readers decode by the
# stored version and the row markers, never by constructor flags, so a
# version-2 store reads with default flags too.
OPTIMIZED_SCHEMA_VERSION: int = 2

# The versions this build reads. Anything else -- 0, 99, a newer one --
# refuses loudly, the shipped convention.
SUPPORTED_SCHEMA_VERSIONS: Tuple[int, ...] = (SCHEMA_VERSION, OPTIMIZED_SCHEMA_VERSION)

# The prefix of a zlib-compressed ``content`` value. Plain text content stays
# ``str``; a compressed row is a ``bytes`` blob carrying this magic, so the
# two are told apart by the stored type and the prefix, never by a flag.
CONTENT_COMPRESSION_MAGIC: bytes = b"RZC1"

# The one-byte format markers of a version-2 ``vector`` blob.
VECTOR_FORMAT_FLOAT32: int = 0
VECTOR_FORMAT_INT8: int = 1

# The single table of the store.
TABLE_NAME: str = "observations"

# The derived facet table (perf-040 S3): one row per (tag slug, key), the
# inverted index of the ``tags`` column kept in sync on every observation
# write/update/delete in the same transaction. It is derived data --
# rebuildable from ``observations`` at any time (the source rows stay
# authoritative, derived RNA) -- so it never carries the schema version and a
# legacy store without it is backfilled on the first writable open. Tags are
# stored as canonical slugs (``candidate_store.normalize_tag_slug``, the
# shared slug precedent), so "Deploy Ops" and "#deploy-ops" are one tag.
TAGS_TABLE_NAME: str = "tags"

# The advisory default adapter name; a host registers it under any name it
# chooses through ``memory_stack.register_adapter``.
DEFAULT_NAME: str = "local"

# The exact refusal for an unconfirmed reset: destructive, never implicit.
RESET_REFUSAL_MESSAGE: str = (
    "local store reset is destructive; pass confirm=True to purge the "
    "derived rows"
)

# Concurrent first-creation race (T17): the bounded deadline a writable open
# waits for an in-progress creation to commit its schema stamp before the
# loud version gate refuses a version-0 file as a remnant, and the poll
# interval of that wait. Creation commits in milliseconds, so the deadline
# only bounds the wait for a file that is genuinely unstamped (an interrupted
# creation); a version-0 file still unstamped when it passes refuses loudly,
# the shipped convention. The quiet path (a non-zero version) pays nothing.
_CREATION_WAIT_SECONDS: float = 5.0
_CREATION_RETRY_SLEEP_SECONDS: float = 0.01

# The shipped record fields a mapping item may carry; everything else a
# mapping carries rides along as canonical-JSON metadata.
RECORD_FIELDS: Tuple[str, ...] = (
    "id",
    "title",
    "content",
    "source",
    "tags",
    "valid_from",
    "salience",
    "valence",
)

# The store's schema, created once on the first write and idempotent after.
SCHEMA_SQL: str = f"""
CREATE TABLE IF NOT EXISTS {TABLE_NAME} (
    key TEXT PRIMARY KEY NOT NULL,
    id TEXT NOT NULL,
    title TEXT NOT NULL,
    content TEXT NOT NULL,
    source TEXT NOT NULL DEFAULT '',
    tags TEXT NOT NULL,
    valid_from TEXT,
    salience REAL NOT NULL DEFAULT 0.0,
    valence REAL NOT NULL DEFAULT 0.0,
    metadata TEXT NOT NULL DEFAULT '{{}}',
    vector BLOB,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
)
"""

# The idempotent upsert: an existing key is updated in place, ``created_at``
# preserved (it is not in the update list), ``updated_at`` replaced.
UPSERT_SQL: str = f"""
INSERT INTO {TABLE_NAME} (
    key, id, title, content, source, tags, valid_from,
    salience, valence, metadata, vector, created_at, updated_at
) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
ON CONFLICT(key) DO UPDATE SET
    id = excluded.id,
    title = excluded.title,
    content = excluded.content,
    source = excluded.source,
    tags = excluded.tags,
    valid_from = excluded.valid_from,
    salience = excluded.salience,
    valence = excluded.valence,
    metadata = excluded.metadata,
    vector = excluded.vector,
    updated_at = excluded.updated_at
"""

SELECT_COLUMNS: str = (
    "key, id, title, content, source, tags, valid_from, "
    "salience, valence, metadata, vector, created_at, updated_at"
)

# The derived facet table and its index on tag, created idempotently on the
# first writable open (a legacy store is backfilled there too).
TAGS_SCHEMA_SQL: str = f"""
CREATE TABLE IF NOT EXISTS {TAGS_TABLE_NAME} (
    tag TEXT NOT NULL,
    key TEXT NOT NULL
)
"""

TAGS_INDEX_SQL: str = f"""
CREATE INDEX IF NOT EXISTS tags_tag_idx ON {TAGS_TABLE_NAME}(tag)
"""

TAGS_INSERT_SQL: str = f"""
INSERT INTO {TAGS_TABLE_NAME} (tag, key) VALUES (?, ?)
"""

# The derived write-counter table (ontological-perf T1b): a single row whose
# ``counter`` increments on every committed content mutation -- ``write`` /
# ``write_batch``, a real ``delete``, a non-empty ``reset``. It is the O(1)
# invalidation signal the opt-in candidate bound reads through
# ``content_fingerprint()``, so a search over an unchanged store never re-reads
# the rows. Like the facet table it is derived data: it never moves the schema
# version, and a store written before it existed simply reports no fingerprint
# (its first writable open creates the table at zero).
META_TABLE_NAME: str = "meta"

META_SCHEMA_SQL: str = f"""
CREATE TABLE IF NOT EXISTS {META_TABLE_NAME} (
    id INTEGER PRIMARY KEY,
    counter INTEGER NOT NULL
)
"""

META_INSERT_SQL: str = f"""
INSERT INTO {META_TABLE_NAME} (id, counter) VALUES (1, 0)
"""

META_BUMP_SQL: str = f"""
UPDATE {META_TABLE_NAME} SET counter = counter + 1 WHERE id = 1
"""

META_READ_SQL: str = f"""
SELECT counter FROM {META_TABLE_NAME} WHERE id = 1
"""


@dataclass(frozen=True)
class LocalStoreStats:
    """The on-disk shape of the store, as data -- never a raise on a healthy store.

    ``journal_mode`` is read from the file (``"wal"`` for a store this module
    opened); ``foreign_keys`` is the pragma this store sets on every
    connection it opens (1, documented -- it is per-connection, so a
    read-only probe cannot observe it back). ``schema_version`` is the stored
    ``PRAGMA user_version``; a store at an unknown version refuses loudly
    before any report. A missing store reports ``present=False`` and creates
    nothing.
    """

    path: str
    present: bool
    schema_version: Optional[int]
    size_bytes: int
    journal_mode: Optional[str]
    foreign_keys: int
    rows: int
    vector_rows: int


@dataclass(frozen=True)
class LocalStoreVerifyReport:
    """The read-only consistency result of the store.

    ``integrity`` is the first row of ``PRAGMA integrity_check`` (``"ok"`` on
    a healthy store). ``key_id_mismatches`` counts rows whose ``key`` differs
    from their ``id`` (the store always writes them equal), ``bad_vectors``
    counts rows whose vector blob is present but damaged (empty or not a
    multiple of 4 bytes). ``valid`` is False exactly when ``errors`` is
    non-empty: a damaged store is reported as data, never silently valid, and
    a failure is never swallowed.
    """

    path: str
    valid: bool
    integrity: Optional[str]
    rows: int
    key_id_mismatches: int
    bad_vectors: int
    errors: Tuple[str, ...]


@dataclass(frozen=True)
class LocalStoreCompactReport:
    """The outcome of one compaction: WAL checkpoint (``TRUNCATE``) + ``VACUUM``.

    The effect: the write-ahead log is folded into the main database and free
    pages are reclaimed. ``wal_checkpointed`` is the number of WAL pages the
    checkpoint folded; ``bytes_before``/``bytes_after`` the main file size.
    A missing store is a documented no-op and creates nothing.
    """

    path: str
    no_op: bool
    reason: Optional[str]
    rows: int
    bytes_before: int
    bytes_after: int
    wal_checkpointed: int


@dataclass(frozen=True)
class LocalStoreResetReport:
    """The outcome of one confirmed reset: derived rows purged, schema kept.

    ``rows_removed`` is how many observation rows were deleted; the schema and
    ``SCHEMA_VERSION`` survive, so the store is immediately usable again.
    """

    path: str
    rows_removed: int
    schema_version: int


@dataclass(frozen=True)
class LocalStoreDeleteReport:
    """The outcome of one per-key delete (S2, the remember-undo primitive).

    ``removed`` is 1 when the key's row was deleted and 0 when the key was
    absent -- a missing key is a safe no-op, never a raise. ``schema_version``
    is the version the delete accepted: always ``SCHEMA_VERSION`` on an
    existing store, because an unknown version refuses loudly before any
    mutation, and ``None`` when the store file is missing and the delete had
    nothing to do.
    """

    path: str
    key: str
    removed: int
    schema_version: Optional[int]

    def __bool__(self) -> bool:
        """Honest truthiness for duck-typed callers: True iff a row was removed."""
        return self.removed > 0


@dataclass(frozen=True)
class LocalStoreRestoreReport:
    """The outcome of one restore: the store contents were replaced atomically.

    ``rows`` is how many observation rows the restored backup carried;
    ``schema_version`` is the version the restore accepted -- always
    ``SCHEMA_VERSION``, because an unknown or older version refuses loudly
    before a single byte is written.
    """

    path: str
    rows: int
    schema_version: int


def _canonical_json(value: Any) -> str:
    """Deterministic bytes for a JSON-safe value: sorted keys, compact separators."""
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def _is_real_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _tag_slugs(tags_json: str) -> List[str]:
    """The canonical slugs of one stored ``tags`` column, deduplicated in order.

    The column is the canonical JSON list ``_prepare`` wrote; an unreadable
    value yields no slugs (the facet index simply misses that row, and the
    rebuild fallback keeps the observations themselves authoritative).
    """
    try:
        tags = json.loads(tags_json)
    except (ValueError, TypeError):
        return []
    if not isinstance(tags, list):
        return []
    slugs: List[str] = []
    seen: Set[str] = set()
    for tag in tags:
        slug = normalize_tag_slug(tag)
        if slug and slug not in seen:
            seen.add(slug)
            slugs.append(slug)
    return slugs


class LocalStore:
    """The opt-in local persistence piece, shaped as the shipped ``MemoryPort``.

    Structural protocol, no base class: ``name``, ``read(key) -> tuple`` and
    ``write(items) -> int``. One sqlite database at the explicit ``path``,
    created on the first non-empty write; the schema version in
    ``PRAGMA user_version`` refuses any unknown version loudly; every
    connection sets ``journal_mode=WAL`` and ``foreign_keys=ON``;
    ``enable_load_extension`` is never called.

    Registration is explicit and loud, never at import:
    ``memory_stack.register_adapter("local", store)``.
    """

    def __init__(
        self,
        path: Union[str, Path],
        *,
        name: str = DEFAULT_NAME,
        clock: Optional[Callable[[], float]] = None,
        quantize_vectors: bool = False,
        compress_content: bool = False,
    ) -> None:
        if not isinstance(path, (str, Path)) or not str(path).strip():
            raise ValueError(
                "local store path must be a non-empty string or Path"
            )
        if not isinstance(name, str) or not name.strip():
            raise ValueError(
                "local store name must be a non-empty string"
            )
        if clock is not None and not callable(clock):
            raise ValueError("local store clock must be a callable")
        if not isinstance(quantize_vectors, bool) or not isinstance(
            compress_content, bool
        ):
            raise ValueError(
                "local store optimization flags must be booleans"
            )
        self._name = name
        self._path = Path(path)
        self._clock: Callable[[], float] = clock if clock is not None else time.time
        # Opt-in storage optimizations (perf-040 S2). They decide the write
        # format of new rows and stamp the store at ``OPTIMIZED_SCHEMA_VERSION``;
        # with both off -- the default -- the store is version 1 with the exact
        # historical bytes. Reads never consult them: decoding follows the
        # stored version and the row markers.
        self._quantize_vectors = quantize_vectors
        self._compress_content = compress_content
        self._conn: Optional[sqlite3.Connection] = None
        # The in-memory inverted facet index (tag slug -> key set) for the
        # standalone candidate path: derived data, built on demand from the
        # ``tags`` table (or rebuilt from ``observations`` on a legacy store)
        # and invalidated on every mutation.
        self._tag_index_cache: Optional[Dict[str, Set[str]]] = None

    # --- port surface ---------------------------------------------------------

    @property
    def name(self) -> str:
        return self._name

    @property
    def path(self) -> Path:
        return self._path

    def read(self, key: str) -> Tuple[Observation, ...]:
        """The observation stored under *key*, as a tuple (zero or one).

        A missing file or key reads as empty and never creates the file. An
        unknown schema version refuses loudly before any read.
        """
        if not isinstance(key, str):
            raise ValueError("local store read needs a string key")
        if not self._path.is_file():
            return ()
        with self._ro_connection() as (conn, version):
            row = conn.execute(
                f"SELECT {SELECT_COLUMNS} FROM {TABLE_NAME} WHERE key = ?",
                (key,),
            ).fetchone()
        if row is None:
            return ()
        return (self._row_to_observation(row, version),)

    def observations(self, keys: Optional[Iterable[str]] = None) -> List[Observation]:
        """Every stored observation, in deterministic ``key`` order. Read-only.

        The standalone candidate path (audit-2026-12 S4) scores the whole store,
        so this returns every row as an ``Observation`` ordered by ``key`` -- the
        store's own primary key, deterministic and stable across runs, exactly
        like ``EngramSource.corpus``'s ``ORDER BY id``. A missing file is an
        empty list and creates nothing; an unknown schema version refuses loudly
        before any read, the same gate ``read`` applies.

        *keys* (perf-040 S3) restricts the read to those keys -- the tagged
        subset the deterministic facet filter names -- still in ``key`` order,
        skipping keys the store does not hold. ``None`` (the default) keeps the
        historical whole-store read exactly as it was.
        """
        if not self._path.is_file():
            return []
        with self._ro_connection() as (conn, version):
            if keys is None:
                rows = conn.execute(
                    f"SELECT {SELECT_COLUMNS} FROM {TABLE_NAME} ORDER BY key ASC"
                ).fetchall()
            else:
                key_list = [str(key) for key in keys]
                if not key_list:
                    return []
                placeholders = ", ".join("?" for _ in key_list)
                rows = conn.execute(
                    f"SELECT {SELECT_COLUMNS} FROM {TABLE_NAME} "
                    f"WHERE key IN ({placeholders}) ORDER BY key ASC",
                    key_list,
                ).fetchall()
        return [self._row_to_observation(row, version) for row in rows]

    def content_fingerprint(self) -> Optional[int]:
        """The O(1) change signal for the store's scoring content (T1b).

        A single-row write counter (the derived ``meta`` table) that increments
        on every committed mutation -- ``write`` / ``write_batch``, a real
        ``delete``, a non-empty ``reset`` -- and is stable while the store is
        unchanged. The opt-in candidate bound reads it to decide whether its
        cached index is still valid, so a search over an unchanged store answers
        from the cache and never re-reads the rows.

        ``None`` when there is nothing to fingerprint: a missing store file, or
        a legacy store written before the counter table existed (its first
        writable open creates the table at zero). Never raises -- a best-effort
        signal whose failure degrades the opt-in to a rebuild, where the real
        read surfaces any error.

        The counter tracks one store's own write history, so it is the exact
        invalidation signal for that store's own cached indexes; ``restore``
        adopts the restored backup's counter, keeping the signal consistent with
        the contents it replaces.
        """
        if not self._path.is_file():
            return None
        try:
            with self._ro_connection() as (conn, _version):
                row = conn.execute(META_READ_SQL).fetchone()
        except (sqlite3.Error, ValueError, OSError):
            return None
        return row[0] if row is not None else None

    # --- derived TAG facets (perf-040 S3) ------------------------------------

    def keys_for_tags(self, tags: Iterable[str]) -> Set[str]:
        """The keys of the observations carrying every given tag (AND).

        The deterministic facet lookup the standalone candidate path uses to
        turn a ``#tag`` query into a subset scan: each tag is normalized with
        the canonical slug rule (``candidate_store.normalize_tag_slug``), the
        in-memory inverted index answers each slug, and the result is the
        intersection -- multiple tags combine with AND. An unknown tag is the
        empty set, never an error; a missing store file answers empty and
        creates nothing. A legacy store without the derived table is answered
        through the rebuild fallback, so the facet works on old files too.
        """
        slugs: List[str] = []
        seen: Set[str] = set()
        for tag in tags or ():
            slug = normalize_tag_slug(tag)
            if slug and slug not in seen:
                seen.add(slug)
                slugs.append(slug)
        if not slugs or not self._path.is_file():
            return set()
        index = self._tag_index()
        result: Optional[Set[str]] = None
        for slug in slugs:
            keys = index.get(slug)
            if keys is None:
                return set()
            result = keys if result is None else (result & keys)
        return set(result) if result else set()

    def tag_index(self) -> Dict[str, frozenset]:
        """The in-memory inverted facet index: tag slug -> frozenset of keys.

        Derived data, built on demand from the ``tags`` table (or rebuilt from
        the ``observations`` ``tags`` column on a legacy store) and invalidated
        on every mutation. A read-only view: mutating it does nothing.
        """
        return {
            slug: frozenset(keys) for slug, keys in self._tag_index().items()
        }

    def _tag_index(self) -> Dict[str, Set[str]]:
        if self._tag_index_cache is None:
            self._tag_index_cache = self._build_tag_index()
        return self._tag_index_cache

    def _build_tag_index(self) -> Dict[str, Set[str]]:
        """The inverted index, from the derived table or the rebuild fallback.

        The ``tags`` table when the store carries it; otherwise (a legacy file
        never written since the facet existed, opened read-only) the index is
        rebuilt from the ``observations`` ``tags`` column -- the same slugs,
        the same key sets, one scan.
        """
        index: Dict[str, Set[str]] = {}
        with self._ro_connection() as (conn, _version):
            exists = conn.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table' "
                "AND name = ?",
                (TAGS_TABLE_NAME,),
            ).fetchone()
            if exists is not None:
                for tag, key in conn.execute(
                    f"SELECT tag, key FROM {TAGS_TABLE_NAME}"
                ):
                    index.setdefault(tag, set()).add(key)
                return index
            rows = conn.execute(
                f"SELECT key, tags FROM {TABLE_NAME}"
            ).fetchall()
        for key, tags_json in rows:
            for slug in _tag_slugs(tags_json):
                index.setdefault(slug, set()).add(key)
        return index

    def _ensure_tags_table(self, conn: sqlite3.Connection) -> None:
        """Create the derived facet table when missing, and backfill it.

        Idempotent and cheap when the table exists. A legacy store (written
        before the facet existed) gets the table on its first writable open,
        backfilled from every stored observation in the same transaction, so
        the derived table is always complete -- never a partial index that
        would silently drop the old rows from a ``#tag`` query.
        """
        exists = conn.execute(
            "SELECT name FROM sqlite_master WHERE type = 'table' "
            "AND name = ?",
            (TAGS_TABLE_NAME,),
        ).fetchone()
        if exists is not None:
            return
        conn.execute(TAGS_SCHEMA_SQL)
        conn.execute(TAGS_INDEX_SQL)
        rows = conn.execute(f"SELECT key, tags FROM {TABLE_NAME}").fetchall()
        conn.executemany(
            TAGS_INSERT_SQL,
            [
                (slug, key)
                for key, tags_json in rows
                for slug in _tag_slugs(tags_json)
            ],
        )
        conn.commit()

    def _ensure_meta_table(self, conn: sqlite3.Connection) -> None:
        """Create the derived write-counter table when missing, with its one row.

        Idempotent and cheap once the table exists. A legacy store (written
        before the counter existed) gets the table on its first writable open,
        seeded at zero; the counter then tracks every mutation from there on.
        It is derived data, so it never moves the schema version.
        """
        conn.execute(META_SCHEMA_SQL)
        if conn.execute(META_READ_SQL).fetchone() is None:
            conn.execute(META_INSERT_SQL)
            conn.commit()

    def _sync_tags(self, conn: sqlite3.Connection, key: str, tags_json: str) -> None:
        """Keep the derived facet rows of *key* in step with its row.

        The key's old tag rows go and its new ones come, in the caller's
        transaction: after a write the table mirrors the ``tags`` column
        exactly, and an update that drops a tag drops its facet row too.
        """
        conn.execute(
            f"DELETE FROM {TAGS_TABLE_NAME} WHERE key = ?", (key,)
        )
        slugs = _tag_slugs(tags_json)
        if slugs:
            conn.executemany(
                TAGS_INSERT_SQL, [(slug, key) for slug in slugs]
            )

    def write(self, items: Iterable) -> int:
        """Store *items*; return how many were accepted.

        Every item is validated before the first write (all-or-nothing), the
        batch may not carry duplicate keys, and input items are never mutated.
        An item whose key already exists updates its row in place:
        ``created_at`` is preserved and ``updated_at`` comes from the
        injectable clock, so re-writing identical items is idempotent. An
        empty batch writes nothing and creates nothing.

        The single-call surface; the batch body lives in ``write_batch``
        (memory-migration T5), so both travel the one validated upsert path
        and the one commit.
        """
        return self.write_batch(items)

    def write_batch(self, items: Iterable) -> int:
        """Store *items* as ONE transaction; return how many were accepted.

        The batch-write capability the migration ingest needs
        (memory-migration T5): the same validated all-or-nothing upsert
        ``write`` performs -- every item validated before the first write, no
        duplicate keys, inputs never mutated, the derived facet table kept in
        step in the same transaction -- named for the batch case, so a caller
        ingesting a large batch states the intent and the whole batch lands
        as ONE commit instead of N per-record writes. One invalid row refuses
        the whole batch: nothing is written, exactly like ``write``. An empty
        batch writes nothing and creates nothing. The version gate is
        unchanged: the writable connection comes from ``_rw_connection`` like
        every other mutator.
        """
        batch = tuple(items)
        if not batch:
            return 0
        prepared = [self._prepare(item) for item in batch]
        seen = set()
        for row in prepared:
            if row[0] in seen:
                raise ValueError(
                    f"local store write contains duplicate key {row[0]!r}"
                )
            seen.add(row[0])
        stamp = self._iso()
        conn = self._rw_connection()
        version = conn.execute("PRAGMA user_version").fetchone()[0]
        for row in prepared:
            conn.execute(
                UPSERT_SQL, self._encode_row(row, version) + (stamp, stamp)
            )
            # The derived facet table follows the row in the same transaction
            # (perf-040 S3): the key's old tag rows go, its new ones come.
            self._sync_tags(conn, row[0], row[5])
        # The write counter follows the rows in the same transaction
        # (ontological-perf T1b): the opt-in candidate bound's O(1) fingerprint
        # changes exactly when the stored content does.
        conn.execute(META_BUMP_SQL)
        conn.commit()
        self._tag_index_cache = None
        return len(batch)

    def delete(self, key: str) -> LocalStoreDeleteReport:
        """Delete the observation row(s) stored under *key*; report the outcome.

        A missing key is a safe no-op (``removed=0``), never a raise, and a
        missing store file creates nothing. An existing store goes through the
        same writable connection and loud version gate as every other mutator
        (``_rw_connection``); the delete is committed before the report.
        """
        if not isinstance(key, str):
            raise ValueError("local store delete needs a string key")
        if not self._path.is_file():
            return LocalStoreDeleteReport(
                path=str(self._path),
                key=key,
                removed=0,
                schema_version=None,
            )
        conn = self._rw_connection()
        cursor = conn.execute(
            f"DELETE FROM {TABLE_NAME} WHERE key = ?", (key,)
        )
        removed = cursor.rowcount
        # The derived facet rows follow the observation in the same
        # transaction (perf-040 S3).
        conn.execute(
            f"DELETE FROM {TAGS_TABLE_NAME} WHERE key = ?", (key,)
        )
        if removed > 0:
            # The write counter follows a real deletion in the same transaction
            # (ontological-perf T1b); a no-op delete leaves it untouched.
            conn.execute(META_BUMP_SQL)
        conn.commit()
        self._tag_index_cache = None
        return LocalStoreDeleteReport(
            path=str(self._path),
            key=key,
            removed=removed,
            schema_version=SCHEMA_VERSION,
        )

    def vector(self, key: str) -> Optional[Tuple[float, ...]]:
        """The stored vector for *key*, exact to float32, or ``None``.

        Decodes the little-endian float32 ``struct`` blob; a damaged blob
        (present but not a whole number of 4-byte floats) refuses loudly.
        """
        if not isinstance(key, str):
            raise ValueError("local store read needs a string key")
        if not self._path.is_file():
            return None
        with self._ro_connection() as (conn, version):
            row = conn.execute(
                f"SELECT vector FROM {TABLE_NAME} WHERE key = ?", (key,)
            ).fetchone()
        if row is None:
            return None
        blob = row[0]
        if blob is None:
            return None
        if not isinstance(blob, (bytes, bytearray)) or len(blob) == 0:
            raise ValueError(
                f"local store vector for key {key!r} is damaged"
            )
        blob = bytes(blob)
        if version == OPTIMIZED_SCHEMA_VERSION:
            return self._decode_vector_blob(blob, key)
        if len(blob) % 4 != 0:
            raise ValueError(
                f"local store vector for key {key!r} is damaged"
            )
        count = len(blob) // 4
        return struct.unpack(f"<{count}f", blob)

    @staticmethod
    def _decode_vector_blob(blob: bytes, key: str) -> Tuple[float, ...]:
        """A version-2 vector blob as floats, dequantized when quantized.

        The one-byte marker decides: ``0`` is the historical float32 payload,
        ``1`` is an int8 quantization whose per-vector scale multiplies the
        signed bytes back into floats. A blob that is neither refuses loudly.
        """
        tag = blob[0]
        if tag == VECTOR_FORMAT_FLOAT32:
            payload = blob[1:]
            if len(payload) == 0 or len(payload) % 4 != 0:
                raise ValueError(
                    f"local store vector for key {key!r} is damaged"
                )
            return struct.unpack(f"<{len(payload) // 4}f", payload)
        if tag == VECTOR_FORMAT_INT8:
            if len(blob) < 5:
                raise ValueError(
                    f"local store vector for key {key!r} is damaged"
                )
            (scale,) = struct.unpack("<f", blob[1:5])
            quantized = struct.unpack(f"<{len(blob) - 5}b", blob[5:])
            return tuple(value * scale for value in quantized)
        raise ValueError(
            f"local store vector for key {key!r} is damaged"
        )

    def metadata(self, key: str) -> Optional[Dict[str, Any]]:
        """The stored metadata mapping for *key*, or ``None`` when absent.

        The canonical JSON round-trips to the mapping that was stored; a
        damaged metadata column refuses loudly.
        """
        if not isinstance(key, str):
            raise ValueError("local store read needs a string key")
        if not self._path.is_file():
            return None
        with self._ro_connection() as (conn, _version):
            row = conn.execute(
                f"SELECT metadata FROM {TABLE_NAME} WHERE key = ?", (key,)
            ).fetchone()
        if row is None:
            return None
        try:
            loaded = json.loads(row[0])
        except (ValueError, TypeError) as exc:
            raise ValueError(
                f"local store metadata for key {key!r} is damaged: {exc}"
            ) from exc
        if not isinstance(loaded, dict):
            raise ValueError(
                f"local store metadata for key {key!r} is damaged: "
                "the stored value is not an object"
            )
        return loaded

    def close(self) -> None:
        """Release the writable connection, if one is open. Idempotent."""
        if self._conn is not None:
            self._conn.close()
            self._conn = None

    # --- maintenance (E9, S18) --------------------------------------------------

    def stats(self) -> LocalStoreStats:
        """Counts, file size, schema version and pragmas, as data. Read-only.

        A missing store reports ``present=False`` and creates nothing; an
        unknown schema version refuses loudly before any report.
        """
        if not self._path.is_file():
            return LocalStoreStats(
                path=str(self._path),
                present=False,
                schema_version=None,
                size_bytes=0,
                journal_mode=None,
                foreign_keys=1,
                rows=0,
                vector_rows=0,
            )
        with self._ro_connection() as (conn, version):
            schema_version = version
            journal_mode = conn.execute("PRAGMA journal_mode").fetchone()[0]
            rows = conn.execute(
                f"SELECT COUNT(*) FROM {TABLE_NAME}"
            ).fetchone()[0]
            vector_rows = conn.execute(
                f"SELECT COUNT(*) FROM {TABLE_NAME} WHERE vector IS NOT NULL"
            ).fetchone()[0]
        return LocalStoreStats(
            path=str(self._path),
            present=True,
            schema_version=schema_version,
            size_bytes=self._path.stat().st_size,
            journal_mode=journal_mode,
            foreign_keys=1,
            rows=rows,
            vector_rows=vector_rows,
        )

    def verify(self) -> LocalStoreVerifyReport:
        """SQLite integrity check plus row-count consistency, as a report.

        Read-only. A missing store is valid and empty (the shipped convention).
        An unknown schema version refuses loudly; a damaged store is reported
        with ``valid=False`` and its errors named -- a failure is never
        swallowed, and a healthy store raises nothing.
        """
        errors: List[str] = []
        if not self._path.is_file():
            return LocalStoreVerifyReport(
                path=str(self._path),
                valid=True,
                integrity=None,
                rows=0,
                key_id_mismatches=0,
                bad_vectors=0,
                errors=(),
            )
        rows = 0
        integrity: Optional[str] = None
        mismatches = 0
        bad_vectors = 0
        try:
            with self._ro_connection() as (conn, version):
                integrity = conn.execute("PRAGMA integrity_check").fetchone()[0]
                rows = conn.execute(
                    f"SELECT COUNT(*) FROM {TABLE_NAME}"
                ).fetchone()[0]
                mismatches = conn.execute(
                    f"SELECT COUNT(*) FROM {TABLE_NAME} WHERE key <> id"
                ).fetchone()[0]
                if version == OPTIMIZED_SCHEMA_VERSION:
                    bad_vectors = conn.execute(
                        f"SELECT COUNT(*) FROM {TABLE_NAME} WHERE vector IS NOT NULL "
                        "AND (length(vector) = 0 "
                        "OR substr(vector, 1, 1) NOT IN (x'00', x'01') "
                        "OR (substr(vector, 1, 1) = x'00' "
                        "AND (length(vector) - 1) % 4 <> 0) "
                        "OR (substr(vector, 1, 1) = x'01' AND length(vector) < 5))"
                    ).fetchone()[0]
                else:
                    bad_vectors = conn.execute(
                        f"SELECT COUNT(*) FROM {TABLE_NAME} WHERE vector IS NOT NULL "
                        "AND (length(vector) = 0 OR length(vector) % 4 <> 0)"
                    ).fetchone()[0]
        except sqlite3.Error as exc:
            errors.append(f"the store could not be read: {exc}")
        except ValueError as exc:
            # The loud unknown-version refusal is re-raised, never reported:
            # an unknown version is a refusal, not data.
            if "unsupported version" in str(exc):
                raise
            errors.append(str(exc))
        if integrity is not None and integrity != "ok":
            errors.append(f"integrity_check: {integrity}")
        if mismatches:
            errors.append(f"{mismatches} row(s) where key <> id")
        if bad_vectors:
            errors.append(f"{bad_vectors} row(s) with a damaged vector blob")
        return LocalStoreVerifyReport(
            path=str(self._path),
            valid=not errors,
            integrity=integrity,
            rows=rows,
            key_id_mismatches=mismatches,
            bad_vectors=bad_vectors,
            errors=tuple(errors),
        )

    def compact(self) -> LocalStoreCompactReport:
        """Checkpoint the WAL (``TRUNCATE``) and ``VACUUM`` the file.

        The documented effect: the write-ahead log is folded into the main
        database and free pages reclaimed. A missing store is a no-op and
        creates nothing; a healthy store raises nothing.
        """
        if not self._path.is_file():
            return LocalStoreCompactReport(
                path=str(self._path),
                no_op=True,
                reason="store file missing",
                rows=0,
                bytes_before=0,
                bytes_after=0,
                wal_checkpointed=0,
            )
        conn = self._rw_connection()
        bytes_before = self._path.stat().st_size
        rows = conn.execute(
            f"SELECT COUNT(*) FROM {TABLE_NAME}"
        ).fetchone()[0]
        # VACUUM first, then the TRUNCATE checkpoint: the checkpoint folds
        # the vacuum's own WAL frames away too, so the WAL ends at zero.
        conn.execute("VACUUM")
        checkpoint = conn.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()
        bytes_after = self._path.stat().st_size
        return LocalStoreCompactReport(
            path=str(self._path),
            no_op=False,
            reason=None,
            rows=rows,
            bytes_before=bytes_before,
            bytes_after=bytes_after,
            wal_checkpointed=checkpoint[2],
        )

    def backup(self, path: Union[str, Path]) -> Path:
        """Atomic copy of the store through the sqlite3 backup API.

        Copies into a temp sibling in the destination directory and replaces
        the destination with ``os.replace``; an existing destination is
        replaced. The source is never mutated -- the backup API only reads it
        -- and the copy carries the same schema version. Returns the
        destination path. A missing source refuses loudly.
        """
        if not self._path.is_file():
            raise ValueError(
                f"local store backup needs an existing store file at "
                f"{str(self._path)!r}"
            )
        dest = Path(path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        temp_path = dest.with_name(f".{dest.name}.{os.getpid()}.tmp")
        source_conn = self._rw_connection()
        try:
            dest_conn = sqlite3.connect(str(temp_path))
            try:
                source_conn.backup(dest_conn)
            finally:
                dest_conn.close()
            os.replace(temp_path, dest)
        except BaseException:
            try:
                os.unlink(temp_path)
            except OSError:
                pass
            raise
        return dest

    def restore(self, path: Union[str, Path]) -> LocalStoreRestoreReport:
        """Atomically replace the store contents with a backup file (S3).

        The counterpart of ``backup``: *path* is a store file produced by
        ``backup`` (a plain sqlite copy). The backup is validated before a
        single byte is written -- it must exist, be a readable sqlite
        database, carry ``SCHEMA_VERSION`` in ``PRAGMA user_version`` (an
        unknown or older-than-supported version refuses loudly, the shipped
        convention), hold the ``observations`` table and pass ``PRAGMA
        integrity_check`` -- and only then replaces the store contents
        atomically (temp sibling in the store directory plus ``os.replace``),
        dropping the stale WAL and SHM siblings of the old contents. The
        source backup is never mutated. A refused or failed restore leaves the
        store exactly as it was; ``stats()`` and ``verify()`` work on the
        restored store.
        """
        source = Path(path)
        if not source.is_file():
            raise ValueError(
                f"local store restore needs an existing backup file at "
                f"{str(source)!r}"
            )
        # Validate the backup read-only, before touching the store at all.
        try:
            source_conn = sqlite3.connect(
                source.resolve().as_uri() + "?mode=ro", uri=True
            )
        except (sqlite3.Error, OSError) as exc:
            raise ValueError(
                f"local store backup {str(source)!r} is not a readable "
                f"local store backup: {exc}"
            ) from exc
        try:
            version = source_conn.execute("PRAGMA user_version").fetchone()[0]
            if version not in SUPPORTED_SCHEMA_VERSIONS:
                raise ValueError(
                    f"local store backup {str(source)!r} has unsupported "
                    f"version {version!r}; this build reads version "
                    f"{SCHEMA_VERSION}"
                )
            table = source_conn.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table' "
                "AND name = ?",
                (TABLE_NAME,),
            ).fetchone()
            if table is None:
                raise ValueError(
                    f"local store backup {str(source)!r} has no "
                    f"{TABLE_NAME!r} table; it is not a local store backup"
                )
            integrity = source_conn.execute(
                "PRAGMA integrity_check"
            ).fetchone()[0]
            if integrity != "ok":
                raise ValueError(
                    f"local store backup {str(source)!r} is damaged: "
                    f"integrity_check: {integrity}"
                )
            rows = source_conn.execute(
                f"SELECT COUNT(*) FROM {TABLE_NAME}"
            ).fetchone()[0]
        except sqlite3.DatabaseError as exc:
            raise ValueError(
                f"local store backup {str(source)!r} is not a readable "
                f"local store backup: {exc}"
            ) from exc
        finally:
            source_conn.close()
        # The old contents' writable connection and WAL/SHM siblings must not
        # survive the replacement: close the connection, copy the backup into
        # a temp sibling of the store and replace atomically.
        self.close()
        self._path.parent.mkdir(parents=True, exist_ok=True)
        temp_path = self._path.with_name(f".{self._path.name}.{os.getpid()}.tmp")
        try:
            dest_conn = sqlite3.connect(str(temp_path))
            try:
                copy_conn = sqlite3.connect(
                    source.resolve().as_uri() + "?mode=ro", uri=True
                )
                try:
                    copy_conn.backup(dest_conn)
                finally:
                    copy_conn.close()
            finally:
                dest_conn.close()
            os.replace(temp_path, self._path)
        except BaseException:
            try:
                os.unlink(temp_path)
            except OSError:
                pass
            raise
        # The old contents' WAL/SHM siblings belong to the replaced store:
        # dropping them keeps the restored file consistent.
        for suffix in ("-wal", "-shm"):
            stale = self._path.with_name(self._path.name + suffix)
            try:
                stale.unlink()
            except OSError:
                pass
        # The derived facet table must exist and be complete for the restored
        # contents (perf-040 S3): a backup from a pre-facet build carries no
        # ``tags`` table, so it is created and backfilled from the restored
        # observations here, before the report.
        facet_conn = sqlite3.connect(str(self._path))
        try:
            facet_conn.execute("PRAGMA journal_mode=WAL")
            self._ensure_tags_table(facet_conn)
            self._ensure_meta_table(facet_conn)
        finally:
            facet_conn.close()
        self._tag_index_cache = None
        return LocalStoreRestoreReport(
            path=str(self._path),
            rows=rows,
            schema_version=SCHEMA_VERSION,
        )

    def reset(self, *, confirm: bool = False) -> LocalStoreResetReport:
        """The destructive purge of the derived rows -- explicit flag only.

        Refuses loudly without ``confirm=True``
        (``RESET_REFUSAL_MESSAGE``) and on a missing store. With confirmation
        every observation row is deleted and committed; the schema and
        ``SCHEMA_VERSION`` survive, so the store is immediately usable again.
        """
        if not confirm:
            raise ValueError(RESET_REFUSAL_MESSAGE)
        if not self._path.is_file():
            raise ValueError(
                f"no local store file to reset at {str(self._path)!r}; "
                "nothing to purge"
            )
        conn = self._rw_connection()
        rows_removed = conn.execute(
            f"SELECT COUNT(*) FROM {TABLE_NAME}"
        ).fetchone()[0]
        conn.execute(f"DELETE FROM {TABLE_NAME}")
        # The derived facet rows are purged with the observations they index
        # (perf-040 S3), in the same transaction.
        conn.execute(f"DELETE FROM {TAGS_TABLE_NAME}")
        if rows_removed > 0:
            # The write counter follows a real purge in the same transaction
            # (ontological-perf T1b); an empty store is left untouched.
            conn.execute(META_BUMP_SQL)
        conn.commit()
        self._tag_index_cache = None
        return LocalStoreResetReport(
            path=str(self._path),
            rows_removed=rows_removed,
            schema_version=SCHEMA_VERSION,
        )

    # --- internals ---------------------------------------------------------------

    def _iso(self) -> str:
        return datetime.fromtimestamp(self._clock(), tz=timezone.utc).isoformat()

    def _check_version(self, conn: sqlite3.Connection) -> None:
        """The loud unknown-version gate, the shipped refusal convention."""
        version = conn.execute("PRAGMA user_version").fetchone()[0]
        if version not in SUPPORTED_SCHEMA_VERSIONS:
            raise ValueError(
                f"local store file {str(self._path)!r} has unsupported "
                f"version {version!r}; this build reads version "
                f"{SCHEMA_VERSION}"
            )

    def _optimizations_enabled(self) -> bool:
        """Whether this store writes the optimized envelope."""
        return self._quantize_vectors or self._compress_content

    def _migrate_to_optimized(self, conn: sqlite3.Connection) -> None:
        """Rewrite a version-1 store into the optimized envelope, in place.

        The migration path the version gate promises (perf-040 S2): a
        version-1 file opened by a store with an optimization flag on is
        re-encoded on a writable open -- vectors gain their one-byte format
        marker (int8 with its per-vector scale when quantization is on, the
        historical float32 payload otherwise) and content is compressed when
        asked for -- and ``PRAGMA user_version`` moves to
        ``OPTIMIZED_SCHEMA_VERSION`` in the same transaction, so an
        interrupted migration leaves the store at version 1 with its old
        bytes, never half-migrated. A damaged vector blob refuses loudly here
        rather than being carried into the new format.
        """
        rows = conn.execute(
            f"SELECT {SELECT_COLUMNS} FROM {TABLE_NAME} ORDER BY key ASC"
        ).fetchall()
        for row in rows:
            key = row[0]
            content = row[3]
            new_content = (
                self._encode_content(content) if self._compress_content else content
            )
            conn.execute(
                f"UPDATE {TABLE_NAME} SET content = ?, vector = ? WHERE key = ?",
                (new_content, self._migrate_vector_blob(row[10]), key),
            )
        conn.execute(f"PRAGMA user_version={OPTIMIZED_SCHEMA_VERSION}")
        conn.commit()

    def _migrate_vector_blob(self, blob: Optional[bytes]) -> Optional[bytes]:
        """A version-1 float32 blob as a version-2 marked blob."""
        if blob is None:
            return None
        if (
            not isinstance(blob, (bytes, bytearray))
            or len(blob) == 0
            or len(blob) % 4 != 0
        ):
            raise ValueError(
                "local store migration found a damaged vector blob"
            )
        values = struct.unpack(f"<{len(blob) // 4}f", bytes(blob))
        return self._encode_vector(tuple(values))

    def _encode_content(self, content: str) -> Union[str, bytes]:
        """Content as stored: plain text, or a magic-prefixed zlib blob."""
        if not self._compress_content:
            return content
        return CONTENT_COMPRESSION_MAGIC + zlib.compress(content.encode("utf-8"))

    @staticmethod
    def _decode_content(value: Any, version: int) -> str:
        """A stored content value as text, decompressing when marked.

        Version 1 stores plain text, as always. A version-2 row is either
        plain text or a magic-prefixed zlib blob; anything else is damage and
        refuses loudly.
        """
        if version != OPTIMIZED_SCHEMA_VERSION:
            return value
        if isinstance(value, str):
            return value
        if isinstance(value, (bytes, bytearray)) and bytes(value).startswith(
            CONTENT_COMPRESSION_MAGIC
        ):
            return zlib.decompress(
                bytes(value)[len(CONTENT_COMPRESSION_MAGIC):]
            ).decode("utf-8")
        raise ValueError(
            "local store content column is damaged: neither plain text "
            "nor a compressed blob"
        )

    def _encode_vector(
        self, vector: Optional[Tuple[float, ...]]
    ) -> Optional[bytes]:
        """A vector as its version-2 marked blob, quantized when opted in.

        Quantization is per vector: the scale is the vector's largest
        magnitude over 127, each value rounds onto the ``[-127, 127]`` grid
        and dequantizes back through the same scale, so the worst-case error
        is half a grid step (``scale / 2``). With the flag off the payload is
        the historical float32 bytes behind a zero marker.
        """
        if vector is None:
            return None
        if not self._quantize_vectors:
            return bytes([VECTOR_FORMAT_FLOAT32]) + struct.pack(
                f"<{len(vector)}f", *vector
            )
        magnitude = max((abs(value) for value in vector), default=0.0)
        scale = magnitude / 127.0 if magnitude > 0.0 else 1.0
        quantized = [
            max(-127, min(127, int(round(value / scale)))) for value in vector
        ]
        return (
            bytes([VECTOR_FORMAT_INT8])
            + struct.pack("<f", scale)
            + struct.pack(f"<{len(quantized)}b", *quantized)
        )

    def _encode_row(self, row: Tuple, version: int) -> Tuple:
        """One validated row as upsert bytes for the store's stored version.

        Version 1 is the historical encoding, byte for byte: plain text
        content and a raw little-endian float32 vector blob. Version 2 is the
        optimized envelope: content compressed when the store opts in, and
        vectors carrying their one-byte format marker, so a version-2 store
        can hold either kind and a reader needs no flags to decode it.
        """
        (
            key,
            key_id,
            title,
            content,
            source,
            tags,
            valid_from,
            salience,
            valence,
            metadata_text,
            vector,
        ) = row
        if version == OPTIMIZED_SCHEMA_VERSION:
            content = self._encode_content(content)
            vector_blob = self._encode_vector(vector)
        else:
            vector_blob = (
                struct.pack(f"<{len(vector)}f", *vector)
                if vector is not None
                else None
            )
        return (
            key,
            key_id,
            title,
            content,
            source,
            tags,
            valid_from,
            salience,
            valence,
            metadata_text,
            vector_blob,
        )

    def _rw_connection(self) -> sqlite3.Connection:
        """The writable connection, opening (and initializing) the file on demand.

        The file is created only here -- on a write, a backup or a confirmed
        reset -- with the documented pragmas and the schema version stamped.
        Creation is ATOMIC (T17): the stamp, the schema and the derived-table
        seeding land in ONE ``BEGIN IMMEDIATE`` transaction, so concurrent
        first-creators serialize on the write lock and can never interleave --
        a creator either wins the whole creation or finds the store already
        stamped and proceeds through the version gate. An existing file is
        version-checked before any schema touch; a version-0 file is treated
        as "creation in progress" and the open waits for its stamp within a
        bounded deadline (``_CREATION_WAIT_SECONDS``) before the loud version
        gate refuses it as a remnant of an interrupted creation.
        """
        if self._conn is not None:
            return self._conn
        existed = self._path.is_file()
        self._path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(self._path))
        try:
            self._set_wal(conn)
            conn.execute("PRAGMA foreign_keys=ON")
            if existed:
                self._await_creation_stamp(conn)
                self._check_version(conn)
                version = conn.execute("PRAGMA user_version").fetchone()[0]
                if version == SCHEMA_VERSION and self._optimizations_enabled():
                    self._migrate_to_optimized(conn)
            else:
                self._atomic_create(conn)
            # The derived facet table (perf-040 S3) exists on every writable open:
            # created for a new store, backfilled for a legacy one, a no-op once
            # it is there. It is derived data, so it never moves the schema
            # version and the observation bytes stay exactly as they were.
            self._ensure_tags_table(conn)
            self._ensure_meta_table(conn)
        except BaseException:
            conn.close()
            raise
        self._conn = conn
        return conn

    def _set_wal(self, conn: sqlite3.Connection) -> None:
        """Switch the file to WAL mode, retrying transient lock contention.

        ``PRAGMA journal_mode=WAL`` needs an exclusive lock to rewrite the
        file header and fails IMMEDIATELY (``database is locked`` -- the busy
        handler does not wait out the header-switch upgrade) when another
        connection holds the write lock, which concurrent first-creators do
        constantly: that immediate refusal was the old race's dominant failure
        mode. The switch is a no-op once the file is already WAL, so the first
        creator to grab the lock pays it and every other creator's retry finds
        the file already in WAL; retrying within a bounded deadline lets a
        creator wait out the contention instead of abandoning the open (which
        would orphan the version-0 file ``connect`` just created).
        """
        deadline = time.monotonic() + _CREATION_WAIT_SECONDS
        while True:
            try:
                conn.execute("PRAGMA journal_mode=WAL")
                return
            except sqlite3.OperationalError:
                if time.monotonic() < deadline:
                    time.sleep(_CREATION_RETRY_SLEEP_SECONDS)
                    continue
                raise

    def _await_creation_stamp(self, conn: sqlite3.Connection) -> None:
        """Wait for an in-progress creation to commit its schema stamp.

        A version-0 file on the writable path is either a concurrent
        first-creator that has not committed its stamp yet (the file exists,
        the creation transaction has not landed) or a remnant of an
        interrupted creation. The two are told apart only by time: the open
        waits for the stamp within ``_CREATION_WAIT_SECONDS`` -- creation
        commits in milliseconds -- and leaves the loud version gate to refuse
        a file that is still unstamped when the deadline passes (the remnant
        convention). A non-zero version returns at once, so the quiet path
        and every already-stamped store pay nothing. The wait never holds the
        write lock, so it can never block the creator it is waiting for.
        """
        deadline = time.monotonic() + _CREATION_WAIT_SECONDS
        while True:
            version = conn.execute("PRAGMA user_version").fetchone()[0]
            if version != 0:
                return
            if time.monotonic() >= deadline:
                return
            time.sleep(_CREATION_RETRY_SLEEP_SECONDS)

    def _atomic_create(self, conn: sqlite3.Connection) -> None:
        """Create the store schema in ONE atomic transaction (T17).

        The whole creation -- the ``PRAGMA user_version`` stamp, the schema
        and the derived-table seeding -- lands in a single ``BEGIN IMMEDIATE``
        transaction, so concurrent first-creators serialize on the write lock
        and can never interleave: the winner stamps and seeds atomically (the
        stamp and the schema become visible together, never one without the
        other), and a loser that waited on the lock finds the store already
        stamped and proceeds through the version gate instead of seeding a
        second time. A version-0 file with no schema inside the lock is this
        creator's own fresh path (the file appeared after the ``is_file()``
        check, or a remnant inside that check window): creation is the only
        writer of a fresh path, so it stamps it. An unknown version still
        refuses loudly, and an optimization-enabled creator migrates a
        version-1 store in place exactly as the existing-file path does.
        """
        stamped = (
            OPTIMIZED_SCHEMA_VERSION
            if self._optimizations_enabled()
            else SCHEMA_VERSION
        )
        deadline = time.monotonic() + _CREATION_WAIT_SECONDS
        while True:
            try:
                conn.execute("BEGIN IMMEDIATE")
                break
            except sqlite3.OperationalError:
                # The write lock is held by another creator mid-creation:
                # wait it out within the bounded deadline, then raise.
                if time.monotonic() < deadline:
                    time.sleep(_CREATION_RETRY_SLEEP_SECONDS)
                    continue
                raise
        version = conn.execute("PRAGMA user_version").fetchone()[0]
        has_table = conn.execute(
            "SELECT name FROM sqlite_master WHERE type = 'table' AND name = ?",
            (TABLE_NAME,),
        ).fetchone() is not None
        if version == 0 and not has_table:
            # This creator wins the fresh path: stamp + schema + derived
            # seeding in the ONE transaction, so the stamp and the schema
            # commit together and no creator can observe one without the
            # other (the old race's "no such table" and "UNIQUE meta.id"
            # modes are gone). The derived tables are seeded here rather than
            # through ``_ensure_tags_table`` / ``_ensure_meta_table`` because
            # those commit internally, which would split the atomic step.
            conn.execute(f"PRAGMA user_version={stamped}")
            conn.execute(SCHEMA_SQL)
            conn.execute(TAGS_SCHEMA_SQL)
            conn.execute(TAGS_INDEX_SQL)
            conn.execute(META_SCHEMA_SQL)
            conn.execute(META_INSERT_SQL)
            conn.commit()
        elif version == 0:
            # Version 0 with a schema is not a state this build creates;
            # release the lock and refuse loudly, the shipped convention.
            conn.execute("ROLLBACK")
            raise ValueError(
                f"local store file {str(self._path)!r} has unsupported "
                f"version {version!r}; this build reads version "
                f"{SCHEMA_VERSION}"
            )
        else:
            # Another creator already won the fresh path: the store is
            # stamped. Release the lock; the version gate decides (an unknown
            # version still refuses loudly).
            conn.commit()
            if version not in SUPPORTED_SCHEMA_VERSIONS:
                raise ValueError(
                    f"local store file {str(self._path)!r} has unsupported "
                    f"version {version!r}; this build reads version "
                    f"{SCHEMA_VERSION}"
                )
            if version == SCHEMA_VERSION and self._optimizations_enabled():
                self._migrate_to_optimized(conn)

    class _ReadOnlyConnection:
        """A short-lived read-only connection with the loud version gate."""

        def __init__(self, path: Path) -> None:
            self._path = path
            self._conn: Optional[sqlite3.Connection] = None

        def __enter__(self) -> Tuple[sqlite3.Connection, int]:
            self._conn = sqlite3.connect(
                self._path.resolve().as_uri() + "?mode=ro", uri=True
            )
            version = self._conn.execute("PRAGMA user_version").fetchone()[0]
            if version not in SUPPORTED_SCHEMA_VERSIONS:
                self._conn.close()
                raise ValueError(
                    f"local store file {str(self._path)!r} has unsupported "
                    f"version {version!r}; this build reads version "
                    f"{SCHEMA_VERSION}"
                )
            return self._conn, version

        def __exit__(self, exc_type, exc, tb) -> None:
            if self._conn is not None:
                self._conn.close()
                self._conn = None

    def _ro_connection(self) -> "_ReadOnlyConnection":
        return self._ReadOnlyConnection(self._path)

    def _prepare(self, item: Any) -> Tuple:
        """One write item as a full upsert row, or a loud refusal.

        An ``Observation`` carries the shipped fields and no vector; a mapping
        carries the shipped record fields (validated like ``memory_manager``
        validates a record), an optional ``vector`` and its provenance extras
        as canonical-JSON metadata. Nothing about the input is mutated.
        """
        if isinstance(item, Observation):
            key = item.id
            if not isinstance(key, str) or not key.strip():
                raise ValueError(
                    "local store write: record id must be a non-empty string"
                )
            if not isinstance(item.content, str) or not item.content.strip():
                raise ValueError(
                    f"local store write: record content must be a non-empty "
                    f"string (id {key!r})"
                )
            title = item.title
            content = item.content
            source = item.source
            tags = list(item.tags)
            valid_from = item.valid_from
            salience = item.salience
            valence = item.valence
            metadata: Dict[str, Any] = {}
            vector: Optional[Tuple[float, ...]] = None
        elif isinstance(item, Mapping):
            key = item.get("id")
            if not isinstance(key, str) or not key.strip():
                raise ValueError(
                    "local store write: record id must be a non-empty string"
                )
            content = item.get("content")
            if not isinstance(content, str) or not content.strip():
                raise ValueError(
                    f"local store write: record content must be a non-empty "
                    f"string (id {key!r})"
                )
            title = item.get("title")
            if title is None:
                title = key
            source = str(item.get("source") or "")
            tags = item.get("tags")
            if tags is None:
                tags = ()
            if not isinstance(tags, (list, tuple)):
                raise ValueError(
                    "local store write: tags must be a list or tuple when present"
                )
            valid_from = item.get("valid_from")
            if valid_from is not None and not isinstance(valid_from, str):
                raise ValueError(
                    "local store write: valid_from must be a string or None "
                    "when present"
                )
            try:
                salience = _validate_affective(
                    item.get("salience", 0.0), "salience", low=0.0, high=1.0
                )
                valence = _validate_affective(
                    item.get("valence", 0.0), "valence", low=-1.0, high=1.0
                )
            except ValueError:
                # The one interpretation of the affective ranges; the shipped
                # message names the field and the offending value.
                raise
            raw_vector = item.get("vector")
            vector: Optional[Tuple[float, ...]] = None
            if raw_vector is not None:
                if (
                    not isinstance(raw_vector, (list, tuple))
                    or not raw_vector
                    or not all(_is_real_number(value) for value in raw_vector)
                ):
                    raise ValueError(
                        f"local store write: vector for key {key!r} must be "
                        "a non-empty list or tuple of numbers"
                    )
                vector = tuple(float(value) for value in raw_vector)
            metadata = {
                name: value
                for name, value in item.items()
                if name not in RECORD_FIELDS and name != "vector"
            }
        else:
            raise ValueError(
                f"local store write needs an Observation or a mapping, "
                f"got {type(item).__name__}"
            )
        try:
            metadata_text = _canonical_json(metadata)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"local store write: metadata for key {key!r} must be "
                f"JSON-serializable: {exc}"
            ) from exc
        return (
            key,
            key,
            title,
            content,
            source,
            _canonical_json(list(tags)),
            valid_from,
            salience,
            valence,
            metadata_text,
            vector,
        )

    def _row_to_observation(self, row: Tuple, version: int) -> Observation:
        """One stored row as an ``Observation``; the column mapping above is the contract."""
        return Observation(
            id=row[1],
            title=row[2],
            content=self._decode_content(row[3], version),
            source=row[4],
            tags=tuple(json.loads(row[5])),
            valid_from=row[6],
            salience=row[7],
            valence=row[8],
        )