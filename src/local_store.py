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
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

from memory_stack import Observation, _validate_affective

__all__ = [
    "DEFAULT_NAME",
    "RESET_REFUSAL_MESSAGE",
    "SCHEMA_VERSION",
    "TABLE_NAME",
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

# The single table of the store.
TABLE_NAME: str = "observations"

# The advisory default adapter name; a host registers it under any name it
# chooses through ``memory_stack.register_adapter``.
DEFAULT_NAME: str = "local"

# The exact refusal for an unconfirmed reset: destructive, never implicit.
RESET_REFUSAL_MESSAGE: str = (
    "local store reset is destructive; pass confirm=True to purge the "
    "derived rows"
)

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
        self._name = name
        self._path = Path(path)
        self._clock: Callable[[], float] = clock if clock is not None else time.time
        self._conn: Optional[sqlite3.Connection] = None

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
        with self._ro_connection() as conn:
            row = conn.execute(
                f"SELECT {SELECT_COLUMNS} FROM {TABLE_NAME} WHERE key = ?",
                (key,),
            ).fetchone()
        if row is None:
            return ()
        return (self._row_to_observation(row),)

    def observations(self) -> List[Observation]:
        """Every stored observation, in deterministic ``key`` order. Read-only.

        The standalone candidate path (audit-2026-12 S4) scores the whole store,
        so this returns every row as an ``Observation`` ordered by ``key`` -- the
        store's own primary key, deterministic and stable across runs, exactly
        like ``EngramSource.corpus``'s ``ORDER BY id``. A missing file is an
        empty list and creates nothing; an unknown schema version refuses loudly
        before any read, the same gate ``read`` applies.
        """
        if not self._path.is_file():
            return []
        with self._ro_connection() as conn:
            rows = conn.execute(
                f"SELECT {SELECT_COLUMNS} FROM {TABLE_NAME} ORDER BY key ASC"
            ).fetchall()
        return [self._row_to_observation(row) for row in rows]

    def write(self, items: Iterable) -> int:
        """Store *items*; return how many were accepted.

        Every item is validated before the first write (all-or-nothing), the
        batch may not carry duplicate keys, and input items are never mutated.
        An item whose key already exists updates its row in place:
        ``created_at`` is preserved and ``updated_at`` comes from the
        injectable clock, so re-writing identical items is idempotent. An
        empty batch writes nothing and creates nothing.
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
        for row in prepared:
            conn.execute(UPSERT_SQL, row + (stamp, stamp))
        conn.commit()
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
        conn.commit()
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
        with self._ro_connection() as conn:
            row = conn.execute(
                f"SELECT vector FROM {TABLE_NAME} WHERE key = ?", (key,)
            ).fetchone()
        if row is None:
            return None
        blob = row[0]
        if blob is None:
            return None
        if not isinstance(blob, (bytes, bytearray)) or len(blob) == 0 or len(blob) % 4 != 0:
            raise ValueError(
                f"local store vector for key {key!r} is damaged"
            )
        count = len(blob) // 4
        return struct.unpack(f"<{count}f", bytes(blob))

    def metadata(self, key: str) -> Optional[Dict[str, Any]]:
        """The stored metadata mapping for *key*, or ``None`` when absent.

        The canonical JSON round-trips to the mapping that was stored; a
        damaged metadata column refuses loudly.
        """
        if not isinstance(key, str):
            raise ValueError("local store read needs a string key")
        if not self._path.is_file():
            return None
        with self._ro_connection() as conn:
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
        with self._ro_connection() as conn:
            schema_version = conn.execute("PRAGMA user_version").fetchone()[0]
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
            with self._ro_connection() as conn:
                integrity = conn.execute("PRAGMA integrity_check").fetchone()[0]
                rows = conn.execute(
                    f"SELECT COUNT(*) FROM {TABLE_NAME}"
                ).fetchone()[0]
                mismatches = conn.execute(
                    f"SELECT COUNT(*) FROM {TABLE_NAME} WHERE key <> id"
                ).fetchone()[0]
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
            if version != SCHEMA_VERSION:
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
        conn.commit()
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
        if version != SCHEMA_VERSION:
            raise ValueError(
                f"local store file {str(self._path)!r} has unsupported "
                f"version {version!r}; this build reads version "
                f"{SCHEMA_VERSION}"
            )

    def _rw_connection(self) -> sqlite3.Connection:
        """The writable connection, opening (and initializing) the file on demand.

        The file is created only here -- on a write, a backup or a confirmed
        reset -- with the documented pragmas and the schema version stamped.
        An existing file is version-checked before any schema touch.
        """
        if self._conn is not None:
            return self._conn
        existed = self._path.is_file()
        self._path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(self._path))
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA foreign_keys=ON")
        if existed:
            self._check_version(conn)
        else:
            conn.execute(f"PRAGMA user_version={SCHEMA_VERSION}")
            conn.execute(SCHEMA_SQL)
            conn.commit()
        self._conn = conn
        return conn

    class _ReadOnlyConnection:
        """A short-lived read-only connection with the loud version gate."""

        def __init__(self, path: Path) -> None:
            self._path = path
            self._conn: Optional[sqlite3.Connection] = None

        def __enter__(self) -> sqlite3.Connection:
            self._conn = sqlite3.connect(
                self._path.resolve().as_uri() + "?mode=ro", uri=True
            )
            version = self._conn.execute("PRAGMA user_version").fetchone()[0]
            if version != SCHEMA_VERSION:
                self._conn.close()
                raise ValueError(
                    f"local store file {str(self._path)!r} has unsupported "
                    f"version {version!r}; this build reads version "
                    f"{SCHEMA_VERSION}"
                )
            return self._conn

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
        vector_blob = (
            struct.pack(f"<{len(vector)}f", *vector) if vector is not None else None
        )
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
            vector_blob,
        )

    def _row_to_observation(self, row: Tuple) -> Observation:
        """One stored row as an ``Observation``; the column mapping above is the contract."""
        return Observation(
            id=row[1],
            title=row[2],
            content=row[3],
            source=row[4],
            tags=tuple(json.loads(row[5])),
            valid_from=row[6],
            salience=row[7],
            valence=row[8],
        )