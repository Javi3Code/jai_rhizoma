"""Rhizoma Studio: the read-only local web UI (audit backlog B4, S7).

Spec: ``odd/tasks/audit-backlog-impl.md`` S7 -- ``rhiz studio`` serves a local
web UI over the existing modules: memory graph, episode explorer, timeline,
contradictions, provenance, context inspector, backups and retrieval stats.
Read-only views over stored data; no new storage format.

The shape, in one paragraph: a stdlib-only ``http.server`` application that
binds **loopback only** (``127.0.0.1``, ``localhost``, ``::1`` -- anything
else is refused before a socket exists), serves one self-contained HTML page
with inline JS/CSS and no network assets, and answers a closed set of
**GET-only** JSON endpoints over the stored data. Every write method
(POST/PUT/DELETE/PATCH) is refused with 405. The process never writes a byte
to the store, the sidecars or the backups directory: it is a viewer, not a
curation surface.

The control center (audit-v020 S3): the studio grows read-only Gaia
visibility -- ``/api/gaia/status``, ``/api/gaia/review``,
``/api/gaia/quarantine``, ``/api/gaia/trace``, ``/api/gaia/decisions`` and
``/api/gaia/comparison`` -- over the real caretaker state, reporting an
honest ``unavailable`` when gaia never ran instead of inventing data, and
``/api/retrieval-explain``, which explains why each memory is retrieved
(matched terms, score, rank, component evidence) and discloses the
keyword-only parity limit. Observability slice B grows the retrieval trace
panel -- every item carries a score bar value, its component evidence and
per-stage latency in milliseconds, and the store's vector state is disclosed
honestly -- plus the read-only ``/api/export/view``, which serves the
``rhizoma-view/1`` export document built from the stored rows through the
exporter's own validation. On top of that sits the **opt-in admin mode**
(``make_server(..., admin=True)``, never default): a per-session random
token printed by the CLI and sent in ``X-Rhizoma-Admin-Token`` gates the
only two mutations the admin mode can perform -- applying a Gaia plan
(``cure``/``reorder``/``purge``, each through the caretaker's own guards:
reversibility, budgets, the single-flight lock) and restoring a quarantine
item -- behind a non-loopback Host/Origin refusal on every request. Without
the flag or a valid token every mutating request stays refused (405/403) and
the store is unchanged. The admin apply flow is two-step (explorer item 6):
a read-only ``GET /api/admin/gaia/preview`` serves the plan preview -- the
caretaker's own findings pass, ``store_mutated: False`` -- and the confirmed
apply stays the allowlisted POST behind the same token; the gaia view
renders the decision history as an action timeline on a timestamp axis
(inline SVG, stdlib JS only) and every quarantine row carries a confirmed
restore button over the same allowlisted admin route. The explorer
proposal's last open item (item 3) grows two deterministic visualizations
over the existing read-only payloads: the timeline view renders a visual
month strip -- inline-SVG month buckets porting the GPUI crate's 12-month
strip semantics (heat counts, closed-month marks), where a bucket click
filters the episode view to that month with a client-side filter over the
loaded page -- and the graph view renders a deterministic inline-SVG radial
layout ported from the gpui-memory-view crate's closed-form layout math (no
RNG, no external libs), with a node click opening the structured detail and
the two tables kept available behind a table/graph toggle.

The seam: ``make_server``/``serve`` take a *data provider* -- any object with
the read methods ``StudioData`` ships: the eleven original read methods
(``graph``, ``episodes``, ``episode``, ``timeline``, ``contradictions``,
``provenance``, ``context``, ``backups``, ``stats``, ``agent_network``,
``system``) plus the control-center read methods (``gaia_status``,
``gaia_review``, ``gaia_quarantine``, ``gaia_trace``, ``gaia_decisions``,
``gaia_comparison``, ``retrieval_explain``). Tests inject a fake
provider (or a fake store behind the real provider) without SQLite. ``StudioData`` is the shipped provider: it
reads the store through ``SqliteStoreView`` (a read-only sqlite view over the
``LocalStore`` file, refusing an unknown schema version loudly, the shipped
convention) and the sidecars through their own shipped readers
(``contradiction.load_invalidations``, ``rhizoma.load_provenance``), with the
paths resolved cache-style (``NAN_MEMORY_GRAPH_PATH`` /
``NAN_INVALIDATIONS_PATH`` / the sidecar env chain, else beside the store).

The context inspector is a *preview*: it keyword-ranks the stored rows with
the shipped ``candidate_store.keyword_score`` (the same scorer the CLI's
offline path uses) and packs the top rows through ``context_builder.build_context``
under the requested budget. No semantic provider is consulted and no network
is touched: the inspector shows what the keyword path would assemble.

The backups view lists the ``.zip`` bundles in the backups directory and the
sidecar-kind registry the backup module ships (what a bundle can hold); it
never creates, inspects or restores a bundle. The registry is injected by the
product CLI (``rhiz studio`` passes the backup module's ``known_kinds()`` in):
the repository hygiene rule forbids any src module outside the CLI wrapper
from referencing the backup module, so this module stays inert and the single
source of truth stays in the CLI.

Deliberate limits, stated so they are not mistaken for coverage:

* read-only by construction: no endpoint writes, and the store view opens
  every file ``mode=ro``; the UI states plainly that Studio is a read-only
  memory inspector -- it cannot edit memories, resolve contradictions,
  restore backups, modify relations or agent memory;
* the context inspector keyword-ranks the stored rows and says so in the UI:
  keyword matching over the stored text, not the full semantic pipeline, so
  it may not match what ``build_context``/``smart_search`` would return;
* the episode/timeline/graph views read the ``LocalStore`` sqlite file
  directly (read-only) because ``LocalStore`` ships no list API; the schema
  constants are reused from ``local_store``, never restated;
* the graph view's edges come from the ``memory_graph`` sidecar when one
  exists; a missing sidecar is empty edges, never an error;
* provenance is the sidecar ledger filtered by id: a memory with no ledger
  entry reports an empty list, never an invented one;
* the Agent Network readout derives its distributions only from the stored
  rows' scope metadata and reports an explicit unavailable state when no row
  carries any; the System readout reports store shape, tables, backups and
  static server facts, and never exposes environment variables or
  credentials;
* single process, single page, no authentication: it is a loopback tool for
  one user's own machine, and it refuses to bind anywhere else.
"""

from __future__ import annotations

import hmac
import json
import os
import secrets
import socket
import sqlite3
import time
import urllib.parse
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple

from rhizoma.core.candidate_store import keyword_score, normalize_scope
from rhizoma.memory.contradiction import load_invalidations, resolve_invalidations_path
from rhizoma.context.context_builder import (
    build_context,
    item_token_share,
)
from rhizoma.memory.gaia import GaiaError, GaiaLockError
from rhizoma.core.local_store import (
    OPTIMIZED_SCHEMA_VERSION,
    SCHEMA_VERSION as STORE_SCHEMA_VERSION,
    SUPPORTED_SCHEMA_VERSIONS,
    TABLE_NAME,
    LocalStore,
)
from rhizoma.memory.memory_graph import MEMORY_GRAPH_FILENAME, resolve_memory_graph_path
from rhizoma.memory.memory_view_export import export_store_rows
from rhizoma.memory.memory_transactive import (
    KnowsRecord,
    build_index,
    owners_for_scope_kind,
    scope_summary,
)
from rhizoma import load_provenance, note_terms

__all__ = [
    "ADMIN_APPLY_OPS",
    "ADMIN_MUTATION_ROUTES",
    "ADMIN_TOKEN_HEADER",
    "DEFAULT_HOST",
    "DEFAULT_PORT",
    "DEFAULT_STORE_PATH",
    "LOOPBACK_HOSTS",
    "STORE_SCHEMA_VERSION",
    "AdminMode",
    "StudioData",
    "StudioError",
    "SqliteStoreView",
    "build_gaia",
    "make_server",
    "new_admin_token",
    "serve",
    "validate_host",
]

# The bind defaults: loopback, one fixed port the documentation names.
DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8765

# The store convention the studio reads by default: the documented LocalStore
# path (``local_store``'s own example), expanded per call.
DEFAULT_STORE_PATH = "~/.local/share/rhizoma/store.sqlite3"

# The closed list of bindable hosts: loopback only. ``127.0.0.2`` and the rest
# of 127.0.0.0/8 are refused on purpose -- the tool binds the one address the
# documentation names, and a wider range is a decision, not a default.
LOOPBACK_HOSTS = ("127.0.0.1", "localhost", "::1")

# The opt-in admin mode (audit-v020 S3): never default. The client sends the
# per-session random token in this header; the allowlisted mutations below
# are the ONLY writes the admin mode can perform, and each one runs through
# the caretaker's own guards (reversibility, budgets, the single-flight
# lock). Physical deletion (gaia ``expire``) and undo are never exposed here.
ADMIN_TOKEN_HEADER = "X-Rhizoma-Admin-Token"
ADMIN_MUTATION_ROUTES: Tuple[str, ...] = (
    "/api/admin/gaia/apply",
    "/api/admin/gaia/restore",
)
ADMIN_APPLY_OPS: Tuple[str, ...] = ("cure", "reorder", "purge")

# The bounded shapes of the admin and read surfaces.
MAX_ADMIN_BODY_BYTES = 64 * 1024
MAX_RESTORE_KEYS = 100
MAX_KEY_LENGTH = 256
MAX_TRACE_LIMIT = 200
DEFAULT_EXPLAIN_MAX_ITEMS = 20
MAX_EXPLAIN_MAX_ITEMS = 100

# The episode explorer's bounded paging (observability batch, slice A): the
# route never returns the whole store unbounded -- the default page is 50
# rows and a request may ask for at most MAX_EPISODE_LIMIT of them.
DEFAULT_EPISODE_LIMIT = 50
MAX_EPISODE_LIMIT = 500
MAX_EPISODE_OFFSET = 1000000
MAX_EPISODE_FILTER_LENGTH = 256

LOOPBACK_CLIENT_ERROR = (
    "studio serves loopback clients only: the Host/Origin headers must "
    "name a loopback host"
)


class StudioError(RuntimeError):
    """A studio contract was violated (a non-loopback bind, a bad option)."""


def validate_host(host: Any) -> str:
    """*host* if it is one of the loopback hosts, else a loud ``StudioError``.

    The refusal happens before a socket exists, so a refused host never binds
    and never leaves a listener behind.
    """
    if not isinstance(host, str) or host.strip().lower() not in LOOPBACK_HOSTS:
        raise StudioError(
            f"studio binds loopback only; {host!r} is not a loopback host "
            f"(allowed: {', '.join(LOOPBACK_HOSTS)})"
        )
    return host.strip()


# --- the store view ------------------------------------------------------------------


def _row_to_dict(row: tuple, version: int) -> Dict[str, Any]:
    """One ``observations`` row as the JSON shape the views serve.

    The content goes through the store's own decode logic, so a version-2
    row whose content is a magic-prefixed zlib blob is served as text while
    a version-1 row passes through byte-identically (the historical plain
    text); the row markers, never a constructor flag, decide the decode.
    """
    return {
        "id": row[1],
        "title": row[2],
        "content": LocalStore._decode_content(row[3], version),
        "source": row[4],
        "tags": json.loads(row[5]),
        "valid_from": row[6],
        "salience": row[7],
        "valence": row[8],
        "metadata": json.loads(row[9]),
        "has_vector": row[10] is not None,
        "created_at": row[11],
        "updated_at": row[12],
    }


_ROW_COLUMNS = (
    "key, id, title, content, source, tags, valid_from, "
    "salience, valence, metadata, vector, created_at, updated_at"
)


def _like_pattern(value: Any) -> str:
    """A LIKE pattern for *value* with the wildcards escaped literal.

    ``\\``, ``%`` and ``_`` carry their LIKE meaning unless escaped, so a
    search term is matched as the literal substring the user typed.
    """
    escaped = (
        str(value)
        .replace("\\", "\\\\")
        .replace("%", "\\%")
        .replace("_", "\\_")
    )
    return f"%{escaped}%"


class SqliteStoreView:
    """A read-only view over a ``LocalStore`` sqlite file.

    ``LocalStore`` ships no list API, so the studio reads the same file the
    store writes, ``mode=ro``, and reuses the store's own schema constants
    (``local_store.TABLE_NAME`` / ``SUPPORTED_SCHEMA_VERSIONS``) instead of
    restating them. Any version the store build supports (``SCHEMA_VERSION``
    and ``OPTIMIZED_SCHEMA_VERSION``) reads; an unknown schema version refuses
    loudly -- the shipped convention, never a silent empty. A missing file is
    empty and creates nothing: every operation opens the file read-only per
    call and never writes.

    Version-2 rows are decoded, not served raw: content goes through the
    store's own ``LocalStore._decode_content`` (a compressed blob becomes
    text) and ``vector`` through ``LocalStore.vector`` (int8 dequantization
    included), so the views serve the same values the CLI's search path
    does. Version-1 rows keep their byte-identical historical behavior.
    """

    def __init__(self, path: Any) -> None:
        self._path = Path(str(path)).expanduser()

    @property
    def path(self) -> Path:
        return self._path

    def _connect(self) -> Optional[Tuple[sqlite3.Connection, int]]:
        """The read-only connection and the stored version, or ``None``.

        ``None`` when the file is missing; an unknown schema version refuses
        loudly before the connection is handed out.
        """
        if not self._path.is_file():
            return None
        conn = sqlite3.connect(
            f"file:{self._path.resolve()}?mode=ro", uri=True
        )
        version = conn.execute("PRAGMA user_version").fetchone()[0]
        if version not in SUPPORTED_SCHEMA_VERSIONS:
            conn.close()
            raise ValueError(
                f"local store file {str(self._path)!r} has unsupported "
                f"version {version!r}; this build reads versions "
                f"{', '.join(str(v) for v in SUPPORTED_SCHEMA_VERSIONS)}"
            )
        return conn, version

    def rows(
        self,
        *,
        limit: Optional[int] = None,
        offset: int = 0,
        q: Optional[str] = None,
        tag: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """Stored rows, chronological by ``created_at`` then ``id``.

        The optional filters and paging run in SQL: ``q`` is a
        case-insensitive substring match over title and content (LIKE with
        the wildcards escaped, so they stay literal), ``tag`` is an exact
        match over the stored tag array (``json_each``), and ``limit`` /
        ``offset`` page the filtered rows. With no arguments the list stays
        the historical unbounded shape.
        """
        opened = self._connect()
        if opened is None:
            return []
        conn, version = opened
        try:
            where: List[str] = []
            params: List[Any] = []
            if q:
                pattern = _like_pattern(q)
                where.append(
                    "(title LIKE ? ESCAPE '\\' OR content LIKE ? ESCAPE '\\')"
                )
                params.extend([pattern, pattern])
            if tag:
                where.append(
                    "EXISTS (SELECT 1 FROM json_each(tags) WHERE value = ?)"
                )
                params.append(str(tag))
            sql = f"SELECT {_ROW_COLUMNS} FROM {TABLE_NAME}"
            if where:
                sql += " WHERE " + " AND ".join(where)
            sql += " ORDER BY created_at, key"
            if limit is not None:
                sql += " LIMIT ? OFFSET ?"
                params.extend([int(limit), int(offset)])
            cursor = conn.execute(sql, params)
            return [_row_to_dict(row, version) for row in cursor.fetchall()]
        finally:
            conn.close()

    def row(self, id: Any) -> Optional[Dict[str, Any]]:
        """The row stored under *id*, or ``None``."""
        opened = self._connect()
        if opened is None:
            return None
        conn, version = opened
        try:
            cursor = conn.execute(
                f"SELECT {_ROW_COLUMNS} FROM {TABLE_NAME} WHERE key = ?",
                (str(id),),
            )
            row = cursor.fetchone()
            return _row_to_dict(row, version) if row is not None else None
        finally:
            conn.close()

    def vector(self, id: Any) -> Optional[Tuple[float, ...]]:
        """The stored vector for *id*, decoded, or ``None`` when absent.

        The decode goes through the store's own read path, so a version-2
        blob dequantizes by its stored marker (int8 included, within the
        quantization grid half-step) and a version-1 blob is the historical
        raw float32 payload -- the same floats the CLI's search path serves.
        A missing file or key is ``None`` and creates nothing; an unknown
        schema version refuses loudly, the shipped gate.
        """
        return LocalStore(self._path).vector(str(id))

    def tables(self) -> Dict[str, Any]:
        """The table names in the store file, read-only; a missing file is
        ``{"available": False, "names": []}`` and creates nothing."""
        if not self._path.is_file():
            return {"available": False, "names": []}
        conn, _version = self._connect()
        assert conn is not None
        try:
            names = [
                row[0]
                for row in conn.execute(
                    "SELECT name FROM sqlite_master WHERE type='table'"
                    " ORDER BY name"
                ).fetchall()
            ]
        finally:
            conn.close()
        return {"available": True, "names": names}

    def stats(self) -> Dict[str, Any]:
        """The on-disk shape as data; a missing store reports ``present=False``."""
        if not self._path.is_file():
            return {
                "path": str(self._path),
                "present": False,
                "schema_version": None,
                "size_bytes": 0,
                "journal_mode": None,
                "foreign_keys": 1,
                "rows": 0,
                "vector_rows": 0,
            }
        conn, _version = self._connect()
        assert conn is not None
        try:
            schema_version = conn.execute("PRAGMA user_version").fetchone()[0]
            journal_mode = conn.execute("PRAGMA journal_mode").fetchone()[0]
            rows = conn.execute(f"SELECT COUNT(*) FROM {TABLE_NAME}").fetchone()[0]
            vector_rows = conn.execute(
                f"SELECT COUNT(*) FROM {TABLE_NAME} WHERE vector IS NOT NULL"
            ).fetchone()[0]
        finally:
            conn.close()
        return {
            "path": str(self._path),
            "present": True,
            "schema_version": schema_version,
            "size_bytes": self._path.stat().st_size,
            "journal_mode": journal_mode,
            "foreign_keys": 1,
            "rows": rows,
            "vector_rows": vector_rows,
        }


# --- the data provider -----------------------------------------------------------------

# The columns of one ``relations`` row, in the order the graph view reads them
# (``memory_graph``'s own column set; the ids carry the ``i:``/``s:`` encoding
# the sidecar stores).
_RELATION_COLUMNS = "src_id, dst_id, kind, weight, valid_from, invalid_at"


def _decode_id(value: str) -> Any:
    """The id ``memory_graph._encode_id`` encoded, with its original type."""
    if value.startswith("i:"):
        return int(value[2:])
    return value[2:] if value.startswith("s:") else value


class StudioData:
    """The shipped data provider: read-only views over the stored data.

    Every method returns JSON-serializable data and never writes. The store
    arrives as *store* (any object with ``stats()``/``rows()``/``row(id)``,
    the ``SqliteStoreView`` surface -- tests inject a fake) or is built from
    *store_path*; the sidecar paths resolve cache-style when not stated:
    ``NAN_MEMORY_GRAPH_PATH`` / ``NAN_INVALIDATIONS_PATH`` / the sidecar env
    chain, else beside the store file.
    """

    def __init__(
        self,
        store: Any = None,
        *,
        store_path: Any = None,
        graph_path: Any = None,
        invalidations_path: Any = None,
        provenance_path: Any = None,
        backups_dir: Any = None,
        backup_kinds: Any = None,
        gaia: Any = None,
    ) -> None:
        self._store = (
            store
            if store is not None
            else SqliteStoreView(store_path or DEFAULT_STORE_PATH)
        )
        if store_path is not None:
            base = Path(str(store_path)).expanduser()
        elif getattr(self._store, "path", None) is not None:
            base = Path(self._store.path)
        else:
            base = Path(DEFAULT_STORE_PATH).expanduser()
        self._graph_path = (
            str(graph_path)
            if graph_path is not None
            else resolve_memory_graph_path(
                env=os.environ, embedding_cache_path=base
            )
            or str(base.parent / MEMORY_GRAPH_FILENAME)
        )
        self._invalidations_path = (
            str(invalidations_path)
            if invalidations_path is not None
            else resolve_invalidations_path(
                env=os.environ, embedding_cache_path=base
            )
            or str(base.parent / "invalidations.json")
        )
        self._provenance_path = (
            str(provenance_path)
            if provenance_path is not None
            else _first_env(
                ("RHIZOMA_SIDECAR_PATH", "JAI_CTX_SIDECAR_PATH")
            )
            or str(base.parent / "provenance.json")
        )
        self._backups_dir = (
            Path(str(backups_dir)).expanduser()
            if backups_dir is not None
            else base.parent / "backups"
        )
        # The sidecar-kind registry is injected by the product CLI (the one
        # module the hygiene rule exempts): this module never references the
        # backup module itself, so a bare StudioData reports an empty registry
        # rather than a restated copy that could drift.
        self._backup_kinds = list(backup_kinds) if backup_kinds else []
        # The caretaker the gaia views read (audit-v020 S3): injected, never
        # constructed here -- a provider without it reports the honest
        # unavailable readouts instead of inventing gaia state.
        self._gaia = gaia

    @property
    def gaia(self) -> Any:
        """The Gaia caretaker this provider reads, or ``None``."""
        return self._gaia

    def admin_gaia(self) -> Any:
        """A caretaker engine bound to the calling thread, for admin writes.

        ``LocalStore`` caches its writable sqlite connection in the thread
        that first writes, and the HTTP server runs requests on worker
        threads: an admin mutation must therefore run over a freshly built
        engine -- the same store path, the same caretaker state dir and the
        same configuration -- constructed in the request thread. The read
        paths keep using the injected engine, whose reads open short-lived
        connections; the engine's guards run untouched either way.

        A caretaker whose store exposes no ``.path`` refuses loudly (advisory
        A1): falling back to ``DEFAULT_STORE_PATH`` would aim admin writes at
        a store nobody configured, so the rebuild raises instead.
        """
        if self._gaia is None:
            return None
        store_path = getattr(self._gaia.store, "path", None)
        if store_path is None:
            raise RuntimeError(
                "the studio admin mode rebuilds a thread-bound engine over "
                "the caretaker store's path, but the injected gaia store "
                "exposes no .path; refusing to fall back to the default "
                "store -- admin writes would aim at a store nobody configured"
            )
        return build_gaia(store_path, config=self._gaia.config)

    # -- the views ----------------------------------------------------------

    def episodes(
        self,
        *,
        limit: Optional[int] = None,
        offset: int = 0,
        q: Optional[str] = None,
        tag: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """The episode list: stored rows without their content.

        The optional ``limit``/``offset``/``q``/``tag`` reach the store view
        as SQL filters and paging; with no arguments the list stays the
        historical unbounded shape.
        """
        return [
            {
                key: value
                for key, value in row.items()
                if key not in ("content", "metadata")
            }
            for row in self._store.rows(limit=limit, offset=offset, q=q, tag=tag)
        ]

    def episode(self, id: Any) -> Optional[Dict[str, Any]]:
        """One memory in full, or ``None`` when the id is unknown."""
        return self._store.row(id)

    def timeline(self) -> List[Dict[str, Any]]:
        """The dated memories, chronological by ``created_at``."""
        rows = sorted(
            self._store.rows(),
            key=lambda row: (
                row.get("created_at") is None,
                str(row.get("created_at") or ""),
                str(row.get("id")),
            ),
        )
        return [
            {
                "id": row.get("id"),
                "title": row.get("title"),
                "created_at": row.get("created_at"),
                "updated_at": row.get("updated_at"),
                "valid_from": row.get("valid_from"),
            }
            for row in rows
        ]

    def graph(self) -> Dict[str, Any]:
        """The memory graph: store nodes plus the sidecar's relation edges."""
        nodes = [
            {"id": row.get("id"), "title": row.get("title")}
            for row in self._store.rows()
        ]
        return {"nodes": nodes, "edges": self._relations()}

    def contradictions(self) -> List[Dict[str, Any]]:
        """The invalidation sidecar's entries; ``[]`` when it is missing."""
        return load_invalidations(self._invalidations_path)

    def provenance(self, id: Any) -> Dict[str, Any]:
        """The ledger entries recorded for *id*, plus the memory itself."""
        entries = [
            entry
            for entry in load_provenance(self._provenance_path)
            if str(entry.get("id")) == str(id)
        ]
        return {"id": id, "entries": entries, "memory": self.episode(id)}

    def context(self, query: str, max_tokens: int = 2000) -> Dict[str, Any]:
        """A ``build_context`` preview: keyword-ranked stored rows, packed.

        The ranking is the shipped keyword scorer over the stored rows -- the
        same one the CLI's offline path uses -- so the preview is what the
        keyword path would assemble, with no provider and no network.
        """
        terms = note_terms(query)
        results: List[Dict[str, Any]] = []
        for row in self._store.rows():
            results.append(
                {
                    "id": row.get("id"),
                    "title": str(row.get("title") or ""),
                    "content": str(row.get("content") or ""),
                    "keyword_score": keyword_score(
                        terms,
                        str(row.get("title") or ""),
                        str(row.get("content") or ""),
                    ),
                }
            )
        results.sort(key=lambda result: -result["keyword_score"])
        bundle = build_context(results, max_tokens=max_tokens)
        # Each included item carries the token cost build_context charged for
        # its section -- the same rendering and counter the bundle ran, through
        # the module's public seam, so the shares sum to ``tokens_used``
        # exactly (observability slice A; advisory R2-001).
        items = [
            dict(item, tokens=item_token_share(item))
            for item in bundle.items
        ]
        return {
            "query": query,
            "text": bundle.text,
            "items": items,
            "dropped": bundle.dropped,
            "tokens_used": bundle.tokens_used,
            "max_tokens": bundle.max_tokens,
        }

    def backups(self) -> Dict[str, Any]:
        """The bundles in the backups directory plus the registry's kinds."""
        directory = Path(self._backups_dir)
        bundles: List[Dict[str, Any]] = []
        if directory.is_dir():
            for entry in sorted(directory.iterdir()):
                if entry.is_file() and entry.suffix == ".zip":
                    stat = entry.stat()
                    bundles.append(
                        {
                            "name": entry.name,
                            "size_bytes": stat.st_size,
                            "modified_at": datetime.fromtimestamp(
                                stat.st_mtime, tz=timezone.utc
                            ).isoformat(),
                        }
                    )
        return {
            "backups_dir": str(directory),
            "bundles": bundles,
            "known_kinds": self._backup_kinds,
        }

    def stats(self) -> Dict[str, Any]:
        """The store's on-disk shape, as data."""
        return self._store.stats()

    def agent_network(self) -> Dict[str, Any]:
        """The Agent Network readout: scope distributions and who-knows-what.

        Derived only from the stored rows' ``metadata`` scope mappings (the
        ``candidate_store.normalize_scope`` contract). When no row carries
        scope metadata the readout says so honestly -- ``available=False``
        with a reason -- instead of inventing an agent network. The
        transactive part reuses the shipped ``memory_transactive`` index over
        the agent-owned rows (read-only; nothing here authorises anything).
        """
        rows = self._store.rows()
        kinds: Dict[str, int] = {}
        agents: Dict[str, int] = {}
        projects: Dict[str, int] = {}
        users: Dict[str, int] = {}
        visibility: Dict[str, int] = {}
        with_scope = 0
        invalid = 0
        records: List[KnowsRecord] = []
        for row in rows:
            scope = None
            meta = row.get("metadata")
            if isinstance(meta, dict):
                try:
                    scope = normalize_scope(meta)
                except (ValueError, TypeError):
                    # An unknown kind/visibility is data about the row, not
                    # a crash: it counts as invalid and stays out of the
                    # distributions.
                    invalid += 1
            if scope is None:
                continue
            values = {
                "kind": kinds,
                "agent": agents,
                "project": projects,
                "user": users,
                "visibility": visibility,
            }
            present = False
            for field, bucket in values.items():
                value = scope.get(field)
                if value:
                    present = True
                    bucket[value] = bucket.get(value, 0) + 1
            if not present:
                continue
            with_scope += 1
            agent = scope.get("agent")
            if agent:
                records.append(_knows_record(row, agent))
        available = with_scope > 0
        report: Dict[str, Any] = {
            "available": available,
            "reason": (
                None
                if available
                else "no stored row carries agent/scope metadata; the Agent "
                "Network readout is unavailable for this store"
            ),
            "rows": len(rows),
            "rows_with_scope": with_scope,
            "rows_with_invalid_scope": invalid,
            "kinds": kinds,
            "agents": agents,
            "projects": projects,
            "users": users,
            "visibility": visibility,
            "transactive": None,
        }
        if records:
            index = build_index(records)
            report["transactive"] = {
                "owners": [
                    {
                        "owner": owner,
                        "memories": sum(
                            1 for record in records if record.owner == owner
                        ),
                        "topics": sorted(
                            {
                                topic
                                for record in records
                                if record.owner == owner
                                for topic in record.topics
                            }
                        ),
                        "titles": sorted(
                            {
                                record.title
                                for record in records
                                if record.owner == owner and record.title
                            }
                        ),
                    }
                    for owner in owners_for_scope_kind(index, "agent")
                ],
                "scope_summary": [
                    {
                        "scope_kind": row.scope_kind,
                        "owners": list(row.owners),
                        "topics": list(row.topics),
                    }
                    for row in scope_summary(index)
                ],
            }
        return report

    def system(self) -> Dict[str, Any]:
        """The System readout: store shape, tables, backups, server facts.

        Everything here is already available through the read-only store view
        and the shipped endpoints (``stats``/``backups``) plus static facts
        about the server itself. It never exposes environment variables,
        credentials or raw private settings.
        """
        tables_fn = getattr(self._store, "tables", None)
        tables = (
            tables_fn()
            if callable(tables_fn)
            else {
                "available": False,
                "names": [],
                "reason": "the store view does not expose a table listing",
            }
        )
        backups_report = self.backups()
        return {
            "store": self.stats(),
            "tables": tables,
            "backups": backups_report,
            "recovery": {
                "bundles": len(backups_report["bundles"]),
                "known_kinds": backups_report["known_kinds"],
                "note": "studio lists backup bundles only; it never creates, "
                "inspects or restores them -- restoration is ``rhiz restore``.",
            },
            "server": {
                "host": DEFAULT_HOST,
                "bind": "loopback only",
                "methods": ["GET"],
                "read_only": True,
                "write_methods_refused": ["POST", "PUT", "DELETE", "PATCH"],
                "stdlib_only": True,
                "network": "none",
            },
        }

    # -- the gaia visibility and the retrieval explanation (audit-v020 S3) ----

    def _gaia_unavailable(self, reason: str) -> Dict[str, Any]:
        return {"available": False, "reason": reason}

    def _gaia_gate(self) -> Tuple[Any, Optional[Dict[str, Any]]]:
        """The caretaker, or the honest unavailability when it never ran.

        A read view never creates gaia state: with no state directory the
        caretaker has never run, and the view reports that instead of
        inventing data (or creating the very directory it would read).
        """
        if self._gaia is None:
            return None, self._gaia_unavailable(
                "no gaia caretaker is configured for this studio session; "
                "the gaia readout is unavailable"
            )
        if not self._gaia.root.is_dir():
            return None, self._gaia_unavailable(
                "the gaia state directory does not exist yet; gaia has never "
                "run and read views never create state"
            )
        return self._gaia, None

    def gaia_status(self) -> Dict[str, Any]:
        """The caretaker state readout; ``status()`` creates nothing."""
        if self._gaia is None:
            return self._gaia_unavailable(
                "no gaia caretaker is configured for this studio session; "
                "the gaia readout is unavailable"
            )
        report = self._gaia.status()
        report["available"] = True
        return report

    def gaia_review(self) -> Dict[str, Any]:
        """The read-only findings pass (the plan preview).

        ``gaia.review()`` never mutates the memory store (``store_mutated:
        False`` is its own contract); it advances the caretaker's resumable
        cursor and appends to its bounded trace, which is gaia's documented
        behaviour, reused untouched -- never bypassed or reimplemented.
        """
        gaia, missing = self._gaia_gate()
        if missing is not None:
            return missing
        report = gaia.review()
        report["available"] = True
        return report

    def gaia_quarantine(self) -> Dict[str, Any]:
        """The quarantine listing: record metadata only, never content.

        The shipped reader ``gaia._quarantine_records`` is the one operation
        that produces the listing (gaia ships no public quarantine list); the
        view strips the record's content copies -- the store view already
        serves what the store holds, and the listing never adds a second copy.
        """
        gaia, missing = self._gaia_gate()
        if missing is not None:
            return missing
        records = [
            {
                "key": record.get("key"),
                "reason": record.get("reason"),
                "created_at": record.get("created_at"),
                "expires_at": record.get("expires_at"),
                "restored_at": record.get("restored_at"),
                "undone_at": record.get("undone_at"),
                "backup": record.get("backup"),
                "run_id": record.get("run_id"),
            }
            for _, record in gaia._quarantine_records()
        ]
        return {
            "available": True,
            "count": len(records),
            "records": records,
            "note": "the listing carries the record metadata only; the "
                    "quarantine record's content copies stay inside the "
                    "caretaker state, and the store view already serves what "
                    "the store holds",
        }

    def gaia_trace(self, limit: int = 20) -> Dict[str, Any]:
        """The bounded recent trace; trace records never carry memory content."""
        gaia, missing = self._gaia_gate()
        if missing is not None:
            return missing
        _validate_limit(limit)
        report = gaia.trace(limit=limit)
        report["available"] = True
        return report

    def gaia_decisions(self, limit: int = 50) -> Dict[str, Any]:
        """The decision visualization payload: why each item was acted on.

        The reasons come from the caretaker's bounded trace (purge reasons,
        restore sources, cure kinds, reorder actions) -- bounded history only,
        no full memory content copies beyond what the store already shows.
        """
        gaia, missing = self._gaia_gate()
        if missing is not None:
            return missing
        _validate_limit(limit)
        trace = gaia.trace(limit=limit)
        return {
            "available": True,
            "note": "decision reasons from the caretaker's bounded trace: "
                    "why each item was flagged, purged or restored. Bounded "
                    "history only -- trace records never carry memory content.",
            "entries": [
                {
                    "ts": entry.get("ts"),
                    "run_id": entry.get("run_id"),
                    "op": entry.get("op"),
                    "target": entry.get("target"),
                    "outcome": entry.get("outcome"),
                    "detail": entry.get("detail"),
                }
                for entry in trace["entries"]
            ],
            "summary": trace["summary"],
        }

    def gaia_plan_preview(self, op: str) -> Dict[str, Any]:
        """The read-only plan preview for one allowlisted admin apply op.

        The preview reuses the caretaker's own findings pass (``gaia.review``
        -- the shipped plan preview, ``store_mutated: False``: it never
        mutates the memory store) and reports what the selected op would act
        on -- the duplicate groups, low-retention items, contradictions and
        metadata gaps the pass found -- without applying anything. Applying
        the plan stays the separate, confirmed admin POST behind the opt-in
        token (explorer proposal item 6).
        """
        if not isinstance(op, str) or op not in ADMIN_APPLY_OPS:
            raise ValueError(
                "op must be one of " + ", ".join(ADMIN_APPLY_OPS) + f", got {op!r}"
            )
        report = self.gaia_review()
        if not report.get("available"):
            return {
                "available": False,
                "reason": report.get("reason"),
                "op": op,
                "preview": True,
                "store_mutated": False,
            }
        return {
            "available": True,
            "op": op,
            "preview": True,
            "store_mutated": False,
            "note": "read-only plan preview: the caretaker's findings pass "
                    "over the bounded window shows what the selected op "
                    "would act on; applying it is a separate confirmed "
                    "admin POST behind the opt-in token",
            "counts": report["counts"],
            "duplicates": report["duplicates"],
            "contradictions": report["contradictions"],
            "low_retention": report["low_retention"],
            "metadata_gaps": report["metadata_gaps"],
            "window": report.get("window"),
        }

    def gaia_comparison(self, key: str) -> Dict[str, Any]:
        """The before/after comparison for one key: what changes.

        ``before`` is the state the caretaker recorded when it acted (the
        quarantine record's observation); ``after`` is the row as stored now,
        through the read-only store view. No content copies beyond what the
        store already serves.
        """
        if not isinstance(key, str) or not key.strip():
            raise ValueError("gaia comparison needs a non-empty memory id")
        if len(key) > MAX_KEY_LENGTH:
            raise ValueError(
                f"comparison keys are limited to {MAX_KEY_LENGTH} characters"
            )
        gaia, missing = self._gaia_gate()
        if missing is not None:
            return missing
        before = None
        quarantine = None
        found = False
        for _, record in gaia._quarantine_records():
            if record.get("key") == key:
                found = True
                observation = record.get("observation")
                before = (
                    dict(observation)
                    if isinstance(observation, Mapping)
                    else {"content": record.get("content")}
                )
                quarantine = {
                    "reason": record.get("reason"),
                    "created_at": record.get("created_at"),
                    "expires_at": record.get("expires_at"),
                    "restored_at": record.get("restored_at"),
                    "undone_at": record.get("undone_at"),
                    "backup": record.get("backup"),
                    "run_id": record.get("run_id"),
                }
                break
        after = self._store.row(key)
        if not found:
            status = "in-store" if after is not None else "no-record"
        elif quarantine.get("undone_at") is not None:
            status = "undone"
        elif quarantine.get("restored_at") is not None:
            status = "restored"
        else:
            status = "quarantined"
        return {
            "available": True,
            "key": key,
            "found": found,
            "status": status,
            "before": before,
            "after": after,
            "quarantine": quarantine,
            "explanation": "before is the state the caretaker recorded when "
                           "it acted; after is the row as stored now (read-only "
                           "store view); no content copies beyond what the "
                           "store already serves",
        }

    def retrieval_explain(
        self, query: str, max_items: int = DEFAULT_EXPLAIN_MAX_ITEMS
    ) -> Dict[str, Any]:
        """Why each memory is retrieved for *query*, with the keyword evidence.

        The explanation is the shipped keyword path itself: ``note_terms``
        tokenises the query and ``candidate_store.keyword_score`` scores each
        row (one point per term/column match -- the SQL's own math), so every
        item names its matched terms and where they matched. It discloses the
        parity limit plainly: this is the keyword path, not the full semantic
        pipeline, so Studio's output may differ from what MCP ``smart_search``
        would actually return.
        """
        if not isinstance(query, str) or not query.strip():
            raise ValueError("retrieval explanation needs a non-empty query")
        if (
            isinstance(max_items, bool)
            or not isinstance(max_items, int)
            or max_items < 1
            or max_items > MAX_EXPLAIN_MAX_ITEMS
        ):
            raise ValueError(
                "retrieval explanation max_items must be an integer within "
                f"1..{MAX_EXPLAIN_MAX_ITEMS}, got {max_items!r}"
            )
        terms = note_terms(query)
        rows = self._store.rows()
        # Stage 1 -- candidate build: the stored rows matching at least one
        # term, with their per-term evidence (the shipped keyword math). The
        # timing is additive metadata: the retrieval semantics and the scores
        # are untouched (observability slice B).
        started = time.perf_counter()
        candidates: List[Dict[str, Any]] = []
        for row in rows:
            title = str(row.get("title") or "")
            content = str(row.get("content") or "")
            matched: List[Dict[str, Any]] = []
            for term in terms:
                in_title = term in title.lower()
                in_content = term in content.lower()
                if in_title or in_content:
                    matched.append(
                        {"term": term, "in_title": in_title, "in_content": in_content}
                    )
            if not matched:
                continue
            candidates.append(
                {
                    "id": row.get("id"),
                    "title": title,
                    "_title": title,
                    "_content": content,
                    "matched_terms": matched,
                }
            )
        candidates_ms = (time.perf_counter() - started) * 1000.0
        # Stage 2 -- scoring: the shipped keyword scorer, per row (the same
        # call the previous single loop made); the per-row latency is the
        # item's own timing metadata.
        started = time.perf_counter()
        for candidate in candidates:
            row_started = time.perf_counter()
            candidate["score"] = keyword_score(
                terms, candidate["_title"], candidate["_content"]
            )
            candidate["timing_ms"] = {
                "scoring": round((time.perf_counter() - row_started) * 1000.0, 3)
            }
        scoring_ms = (time.perf_counter() - started) * 1000.0
        # Stage 3 -- ranking: the same stable order the previous sort made.
        started = time.perf_counter()
        scored = sorted(
            candidates, key=lambda item: (-item["score"], str(item["id"]))
        )
        ranking_ms = (time.perf_counter() - started) * 1000.0
        total = len(scored)
        returned = scored[:max_items]
        top_score = max((item["score"] for item in returned), default=0.0)
        has_vectors = any(bool(row.get("has_vector")) for row in rows)
        return {
            "query": query,
            "path": "keyword-only",
            "disclosure": (
                "This explanation ranks stored rows with the shipped keyword "
                "path (note_terms + candidate_store.keyword_score), not the "
                "full semantic pipeline: no provider is consulted and no "
                "network is touched, so what Studio shows may differ from the "
                "context the agent would actually retrieve through MCP "
                "smart_search."
            ),
            "has_vectors": has_vectors,
            "vector_disclosure": (
                "the store holds embedding vectors for some rows, so the "
                "semantic pipeline is available to the agent; this "
                "explanation is still the keyword-only path"
                if has_vectors
                else "no stored row carries an embedding vector; this store "
                "has no semantic embeddings and the explanation is the "
                "keyword-only path"
            ),
            "terms": terms,
            "items": [
                {
                    "id": item["id"],
                    "title": item["title"],
                    "score": item["score"],
                    "score_bar": (
                        round(item["score"] / top_score, 3) if top_score else 0.0
                    ),
                    "matched_terms": item["matched_terms"],
                    "evidence": [
                        {
                            "term": entry["term"],
                            "score": int(entry["in_title"])
                            + int(entry["in_content"]),
                            "in_title": entry["in_title"],
                            "in_content": entry["in_content"],
                        }
                        for entry in item["matched_terms"]
                    ],
                    "timing_ms": item["timing_ms"],
                    "rank": index + 1,
                }
                for index, item in enumerate(returned)
            ],
            "timing_ms": {
                "candidates": round(candidates_ms, 3),
                "scoring": round(scoring_ms, 3),
                "ranking": round(ranking_ms, 3),
            },
            "matched": total,
            "returned": len(returned),
            "capped": total > len(returned),
        }

    def export_view(self) -> Dict[str, Any]:
        """The ``rhizoma-view/1`` export document built from the stored rows.

        Read-only: the rows go through the exporter's additive store-row seam
        (``memory_view_export.export_store_rows``) and its own validation, so
        the document is the same validated schema with the same id; nothing is
        written and the store is untouched.
        """
        return export_store_rows(
            self._store.rows(), now=datetime.now(timezone.utc)
        )

    # -- internals ------------------------------------------------------------

    def _relations(self) -> List[Dict[str, Any]]:
        """The sidecar's relation rows; ``[]`` when no sidecar exists."""
        path = Path(self._graph_path) if self._graph_path else None
        if path is None or not path.is_file():
            return []
        conn = sqlite3.connect(f"file:{path.resolve()}?mode=ro", uri=True)
        try:
            cursor = conn.execute(
                f"SELECT {_RELATION_COLUMNS} FROM relations"
                " ORDER BY kind, src_id, dst_id"
            )
            return [
                {
                    "src": _decode_id(row[0]),
                    "dst": _decode_id(row[1]),
                    "kind": row[2],
                    "weight": float(row[3]),
                    "valid_from": row[4],
                    "invalid_at": row[5],
                }
                for row in cursor.fetchall()
            ]
        except sqlite3.Error:
            # A damaged sidecar costs the graph's edges, never the view.
            return []
        finally:
            conn.close()


def _first_env(names: tuple) -> Optional[str]:
    """The first non-blank value among *names*, or ``None``."""
    for name in names:
        raw = os.environ.get(name)
        if raw is not None and str(raw).strip():
            return str(raw).strip()
    return None


def _knows_record(row: Dict[str, Any], owner: str) -> KnowsRecord:
    """One agent-owned stored row as a ``KnowsRecord`` (transactive facts).

    The tags double as topics; an out-of-range or missing salience is carried
    as ``None`` so the shipped record validation never rejects a stored row.
    """
    tags = row.get("tags")
    topics = (
        tuple(tag for tag in tags if isinstance(tag, str) and tag.strip())
        if isinstance(tags, list)
        else ()
    )
    salience = row.get("salience")
    if (
        isinstance(salience, bool)
        or not isinstance(salience, (int, float))
        or not 0.0 <= salience <= 1.0
    ):
        salience = None
    return KnowsRecord(
        id=str(row.get("id")),
        owner=owner,
        scope_kind="agent",
        topics=topics,
        tags=topics,
        title=str(row.get("title") or ""),
        content=str(row.get("content") or ""),
        salience=salience,
    )


def _validate_limit(limit: Any, *, maximum: int = MAX_TRACE_LIMIT) -> int:
    """A bounded positive integer, or a loud ``ValueError``."""
    if (
        isinstance(limit, bool)
        or not isinstance(limit, int)
        or limit < 1
        or limit > maximum
    ):
        raise ValueError(
            f"limit must be an integer within 1..{maximum}, got {limit!r}"
        )
    return limit


# --- the opt-in admin mode and the caretaker factory (audit-v020 S3) -------------------


def new_admin_token() -> str:
    """A fresh per-session random admin token (URL-safe, 32 bytes)."""
    return secrets.token_urlsafe(32)


class AdminMode:
    """The opt-in admin session: a per-session random token, never default.

    The product CLI prints the token when it starts an admin-mode server; a
    client sends it in the ``X-Rhizoma-Admin-Token`` header. Without a valid
    token every mutating request is refused and the store is untouched. The
    token is never served by any GET endpoint, never logged and never stored.
    """

    def __init__(self, token: Any = None) -> None:
        if token is None:
            token = new_admin_token()
        if not isinstance(token, str) or not token.strip():
            raise StudioError(
                "the admin token must be a non-empty string or None, got "
                f"{token!r}"
            )
        self.token = token


def build_gaia(
    store_path: Any = None, *, state_dir: Any = None, config: Any = None
):
    """The Gaia caretaker the studio's gaia views and admin mutations use.

    Lazy imports: studio stays inert about the caretaker on the default path,
    and the engine is constructed only when a host (the CLI's admin mode)
    asks for it. The store is a real ``LocalStore`` over *store_path* and the
    caretaker state lives under *state_dir* (the documented gaia default when
    unstated); *config* reuses an existing caretaker configuration instead of
    building defaults -- every gaia guard (reversibility, budgets, the
    single-flight lock) runs untouched inside ``gaia`` itself; studio never
    bypasses them.
    """
    from gaia import DEFAULT_STATE_DIR, Gaia, GaiaConfig
    from local_store import LocalStore

    path = str(store_path) if store_path is not None else DEFAULT_STORE_PATH
    if config is not None:
        engine_config = config
    else:
        directory = (
            str(state_dir) if state_dir is not None else DEFAULT_STATE_DIR
        )
        engine_config = GaiaConfig(state_dir=directory, store_path=path)
    store = LocalStore(path)
    return Gaia(store, config=engine_config)


def _admin_apply(gaia: Any, payload: Mapping) -> Dict[str, Any]:
    """One allowlisted plan apply: the caretaker's own operation, untouched."""
    op = payload.get("op")
    if not isinstance(op, str) or op not in ADMIN_APPLY_OPS:
        raise ValueError(
            "op must be one of " + ", ".join(ADMIN_APPLY_OPS) + f", got {op!r}"
        )
    report = {"cure": gaia.cure, "reorder": gaia.reorder, "purge": gaia.purge}[op]()
    report = dict(report)
    report["admin"] = {"applied_via": "studio", "op": op}
    return report


def _admin_restore(gaia: Any, payload: Mapping) -> Dict[str, Any]:
    """The allowlisted quarantine restore: strictly validated keys, then
    ``gaia.restore`` -- the record, the trace and the counters are gaia's own,
    so the decision is recorded by the caretaker itself."""
    keys = payload.get("keys")
    if not isinstance(keys, list) or not keys:
        raise ValueError("keys must be a non-empty list of memory ids")
    if len(keys) > MAX_RESTORE_KEYS:
        raise ValueError(f"keys carries more than {MAX_RESTORE_KEYS} ids")
    cleaned: List[str] = []
    for key in keys:
        if not isinstance(key, str) or not key.strip():
            raise ValueError("every restore key must be a non-empty string")
        if len(key) > MAX_KEY_LENGTH:
            raise ValueError(
                f"restore keys are limited to {MAX_KEY_LENGTH} characters"
            )
        if any(char in key for char in ("\x00", "/", "\\")):
            # Quarantine files are sha256-named, so a key can never reach the
            # filesystem -- the refusal keeps the surface strict anyway.
            raise ValueError("restore keys carry path characters; refused")
        if key not in cleaned:
            cleaned.append(key)
    return dict(gaia.restore(cleaned))


def _admin_report(server: Any) -> Dict[str, Any]:
    """The admin disclosure for ``/api/system`` -- the mode and the allowlist,
    never the token itself."""
    admin = getattr(server, "admin", None)
    return {
        "enabled": admin is not None,
        "token_header": ADMIN_TOKEN_HEADER,
        "mutation_routes": list(ADMIN_MUTATION_ROUTES),
        "apply_ops": list(ADMIN_APPLY_OPS),
        "note": "admin mode is opt-in per session: the CLI prints a random "
                "token at startup and only the allowlisted Gaia mutations "
                "above are accepted with it; every other write stays refused.",
    }


# --- the HTTP layer ----------------------------------------------------------------------

INDEX_HTML = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Rhizoma Studio</title>
<style>
  :root { color-scheme: light dark; }
  body { font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
         margin: 0; background: #101418; color: #d7dee6; }
  header { padding: 1rem 1.5rem 0.5rem; border-bottom: 1px solid #2a333d; }
  h1 { font-size: 1.1rem; margin: 0; }
  header p { margin: 0.25rem 0 0; color: #8494a3; font-size: 0.8rem; }
  nav { display: flex; flex-wrap: wrap; gap: 0.4rem; padding: 0.75rem 1.5rem; }
  nav button { font: inherit; font-size: 0.8rem; padding: 0.3rem 0.7rem;
    background: #1a2129; color: #d7dee6; border: 1px solid #2a333d;
    border-radius: 4px; cursor: pointer; }
  nav button.active { background: #2c4a63; border-color: #4a7ba6; }
  main { padding: 0 1.5rem 2rem; }
  table { border-collapse: collapse; width: 100%; font-size: 0.8rem; }
  th, td { text-align: left; padding: 0.3rem 0.6rem; border-bottom: 1px solid #222b34;
    vertical-align: top; }
  th { color: #8494a3; font-weight: normal; }
  tr.clickable { cursor: pointer; }
  tr.clickable:hover td { background: #1a2129; }
  pre { background: #1a2129; border: 1px solid #2a333d; border-radius: 4px;
    padding: 0.75rem; overflow-x: auto; font-size: 0.78rem; white-space: pre-wrap; }
  .muted { color: #8494a3; }
  input { font: inherit; font-size: 0.8rem; padding: 0.3rem 0.5rem;
    background: #1a2129; color: #d7dee6; border: 1px solid #2a333d; border-radius: 4px; }
  .error { color: #e08585; }
  .toolbar { display: flex; flex-wrap: wrap; gap: 0.5rem; align-items: center;
    margin-bottom: 0.75rem; }
  .toolbar button { font: inherit; font-size: 0.8rem; padding: 0.3rem 0.7rem;
    background: #1a2129; color: #d7dee6; border: 1px solid #2a333d;
    border-radius: 4px; cursor: pointer; }
  .bar { background: #1a2129; border: 1px solid #2a333d; border-radius: 4px;
    height: 1rem; max-width: 32rem; overflow: hidden; }
  .bar-fill { background: #4a7ba6; height: 100%; }
  .bar-fill.over { background: #e08585; }
  .row { display: flex; gap: 0.5rem; align-items: center; margin-bottom: 0.75rem; }
  a.detail-link { font: inherit; font-size: 0.8rem; padding: 0.3rem 0.7rem;
    background: #1a2129; color: #7fb0d8; border: 1px solid #2a333d;
    border-radius: 4px; text-decoration: none; cursor: pointer; }
  a.detail-link:hover { background: #2c4a63; }
  .gaia-timeline { background: #1a2129; border: 1px solid #2a333d;
    border-radius: 4px; max-width: 100%; }
  .tl-swatch { display: inline-block; width: 0.6rem; height: 0.6rem;
    border-radius: 2px; margin-right: 0.25rem; vertical-align: middle; }
  .month-cell { cursor: pointer; }
  .month-cell rect:hover { stroke: #7fb0d8; }
  .graph-svg { background: #141a20; border: 1px solid #2a333d;
    border-radius: 4px; max-width: 100%; }
  .graph-node { cursor: pointer; }
  .graph-node:hover { fill: #a8cdea; }
</style>
</head>
<body>
<header>
  <h1>Rhizoma Studio</h1>
  <p>read-only local view over stored memory &mdash; loopback only, offline, GET only</p>
  <p>Studio is a read-only memory inspector: it cannot edit memories, resolve contradictions, restore backups, modify relations or agent memory.</p>
  <p>Gaia review, plan approval, quarantine restore and before/after comparison live behind an opt-in admin mode: a per-session random token in the X-Rhizoma-Admin-Token header, never default; without it every write is refused.</p>
  <div class="toolbar">
    <label><input type="checkbox" id="live-refresh"> live refresh (every 5s)</label>
    <button id="export-view">export view (rhizoma-view/1 JSON)</button>
    <span id="last-updated" class="muted"></span>
  </div>
</header>
<nav id="nav">
  <button data-view="graph">graph</button>
  <button data-view="episodes">episodes</button>
  <button data-view="timeline">timeline</button>
  <button data-view="contradictions">contradictions</button>
  <button data-view="provenance">provenance</button>
  <button data-view="context">context</button>
  <button data-view="backups">backups</button>
  <button data-view="stats">stats</button>
  <button data-view="agent-network">agent network</button>
  <button data-view="system">system</button>
  <button data-view="gaia">gaia</button>
  <button data-view="why-retrieved">why retrieved</button>
</nav>
<main id="view"><p class="muted">loading&hellip;</p></main>
<script>
"use strict";
const main = document.getElementById("view");
const nav = document.getElementById("nav");

// Live refresh (opt-in, default OFF): the checkbox starts an interval that
// re-renders the active view, preserving the input state across the
// re-render; every render stamps the last-updated time. Stdlib JS only.
let currentView = "graph";
let refreshTimer = null;
// Render serialization (advisory R3-live-refresh): every bindView stamps a
// monotonically increasing request id; a response whose id is no longer the
// newest is stale and is discarded, so a slow render can never land after a
// newer one.
let renderSeq = 0;
const REFRESH_MS = 5000;

// The episode explorer's page state: the search, the tag filter and the
// offset, kept across re-renders so a refresh or a page turn keeps them.
const EP_LIMIT = 50;
let epState = { q: "", tag: "", offset: 0, month: "" };

// The graph view's display mode (explorer item 3): "graph" (the
// deterministic SVG layout) or "table" (the two tables, kept so nothing is
// lost); the toggle state survives re-renders like the episode state.
let graphMode = "graph";

// The admin token cache (item 6): the token is typed at runtime (the system
// view's password input or a prompt) and never baked into the source; the
// cache lets the gaia view's quarantine restore buttons reuse a token the
// user already typed in this page session.
let adminTokenCache = "";

function stampUpdated() {
  const el = document.getElementById("last-updated");
  if (el) el.textContent = "last updated " + new Date().toLocaleTimeString();
}

function captureState() {
  const saved = {};
  for (const el of main.querySelectorAll("input[id], select[id]")) {
    saved[el.id] = el.type === "checkbox" ? el.checked : el.value;
  }
  return saved;
}

function restoreState(saved) {
  if (!saved) return;
  for (const el of main.querySelectorAll("input[id], select[id]")) {
    if (!(el.id in saved)) continue;
    if (el.type === "checkbox") el.checked = saved[el.id];
    else el.value = saved[el.id];
  }
}

function tokenBar(used, max) {
  const pct = max > 0 ? Math.min(100, Math.round((used / max) * 100)) : 0;
  return '<div class="token-bar"><div class="bar"><div class="bar-fill' +
    (used > max ? " over" : "") + '" style="width: ' + pct + '%"></div></div></div>' +
    '<p class="muted">tokens_used ' + used + " / " + max + " (" + pct +
    "% of budget)</p>";
}

// The retrieval trace panel's score bar: the item's score against the top
// returned score, as a 0..1 fraction rendered as a fill width.
function scoreBar(value) {
  const pct = Math.max(0, Math.min(100, Math.round((Number(value) || 0) * 100)));
  return '<div class="bar score-bar"><div class="bar-fill" style="width: ' +
    pct + '%"></div></div>';
}

// The Gaia action timeline (explorer item 6): the decisions payload's
// entries placed on a timestamp axis as inline SVG marks -- stdlib JS only,
// no external assets. Each mark hovers (title) with its id, action kind and
// outcome; entries without a parseable timestamp are counted and left off
// the axis, honestly.
function gaiaTimeline(entries) {
  const marks = [];
  let skipped = 0;
  for (const entry of entries) {
    const t = entry.ts ? Date.parse(entry.ts) : NaN;
    if (isNaN(t)) { skipped += 1; continue; }
    marks.push({ t: t, entry: entry });
  }
  if (!marks.length) {
    return '<p class="muted">no timestamped decisions to place on the axis</p>';
  }
  marks.sort((a, b) => a.t - b.t);
  const min = marks[0].t;
  const max = marks[marks.length - 1].t;
  const span = max - min;
  const width = 720, height = 96, pad = 14, axisY = 62;
  const xOf = (t) => span > 0
    ? pad + ((t - min) / span) * (width - 2 * pad)
    : width / 2;
  const colors = {
    purge: "#e08585", cure: "#7fb0d8", reorder: "#c9a86a",
    restore: "#8fc98f", review: "#8494a3"
  };
  let svg = '<svg class="gaia-timeline" viewBox="0 0 ' + width + " " + height +
    '" width="100%" height="' + height + '" xmlns="http://www.w3.org/2000/svg"' +
    ' role="img" aria-label="gaia action timeline">';
  svg += '<line x1="' + pad + '" y1="' + axisY + '" x2="' + (width - pad) +
    '" y2="' + axisY + '" stroke="#2a333d" stroke-width="2"></line>';
  for (const mark of marks) {
    const x = xOf(mark.t);
    const entry = mark.entry;
    const color = colors[entry.op] || "#4a7ba6";
    const target = (entry.target === null || entry.target === undefined)
      ? "-" : entry.target;
    const label = "id: " + target + " | op: " + entry.op +
      " | outcome: " + entry.outcome + " | ts: " + entry.ts;
    svg += '<rect x="' + (x - 4) + '" y="' + (axisY - 22) + '" width="8"' +
      ' height="22" rx="2" fill="' + color + '"><title>' + esc(label) +
      "</title></rect>";
    svg += '<circle cx="' + x + '" cy="' + axisY + '" r="3" fill="' + color +
      '"></circle>';
  }
  svg += '<text x="' + pad + '" y="' + (axisY + 18) + '" fill="#8494a3"' +
    ' font-size="10">' + esc(new Date(min).toISOString()) + "</text>";
  svg += '<text x="' + (width - pad) + '" y="' + (axisY + 18) +
    '" fill="#8494a3" font-size="10" text-anchor="end">' +
    esc(new Date(max).toISOString()) + "</text>";
  svg += "</svg>";
  const legend = Object.keys(colors).map((op) =>
    '<span class="muted"><span class="tl-swatch" style="background:' +
    colors[op] + '"></span>' + esc(op) + "</span>").join(" ");
  return svg + '<p class="muted">' + marks.length + " mark(s) on the axis" +
    (skipped ? "; " + skipped + " entr(ies) without a parseable timestamp" +
      " left off" : "") + "</p>" + '<p class="muted">' + legend + "</p>";
}

// --- explorer proposal item 3: visual timeline + deterministic graph -----------
//
// Both visualizations are additive UI over the existing read-only payloads
// (/api/timeline, /api/graph, /api/episodes): stdlib JS only, no external
// assets, and fully deterministic -- the layout math is ported closed-form
// from gpui-memory-view (state.rs month buckets, layout.rs RadialRings),
// with no RNG and no time-based input, so the same payload always renders
// the same picture.

// The month names of the GPUI timeline strip (state.rs MONTH_NAMES).
const MONTH_NAMES = ["ene", "feb", "mar", "abr", "may", "jun", "jul", "ago", "sep", "oct", "nov", "dic"];

// The ``YYYY-MM`` prefix of an ISO timestamp, or null when it does not parse
// (state.rs month_of: records with an unparseable date contribute to no cell).
function monthKeyOf(value) {
  if (typeof value !== "string") return null;
  const match = /^(\\d\\d\\d\\d)-(\\d\\d)/.exec(value);
  if (!match) return null;
  const month = parseInt(match[2], 10);
  if (month < 1 || month > 12) return null;
  return match[1] + "-" + match[2];
}

// The 12 month cells starting at the earliest created month (state.rs
// timeline()): heat counts per month, closed months marked (a month is
// closed when an invalid_at -- here a graph edge's -- falls in it). Zeros
// are real zeros, never fabricated; an empty corpus yields no cells.
function monthBuckets(rows, closedKeys) {
  let start = null;
  const counts = {};
  for (const row of rows) {
    const key = monthKeyOf(row.created_at);
    if (!key) continue;
    if (start === null || key < start) start = key;
    counts[key] = (counts[key] || 0) + 1;
  }
  if (start === null) return [];
  const startYear = parseInt(start.slice(0, 4), 10);
  const startMonth = parseInt(start.slice(5, 7), 10);
  const cells = [];
  for (let i = 0; i < 12; i++) {
    const total = startYear * 12 + startMonth - 1 + i;
    const year = Math.floor(total / 12);
    const month = (total % 12) + 1;
    const key = year + "-" + (month < 10 ? "0" + month : String(month));
    cells.push({
      key: key,
      label: MONTH_NAMES[month - 1] + " " + String(year % 100).padStart(2, "0"),
      count: counts[key] || 0,
      closed: !!(closedKeys && closedKeys.has(key)),
    });
  }
  return cells;
}

// The month strip: one cell per month bucket -- the fill intensity reflects
// the count (heat), closed months carry a dashed outline and the ``×`` mark
// (state.rs MonthCell). Hovering a cell shows its month and count; clicking
// it filters the episode view to that month (the wiring lives in wireView).
function timelineStrip(cells) {
  if (!cells.length) {
    return '<p class="muted">no dated memories to bucket by month</p>';
  }
  const max = cells.reduce((top, cell) => Math.max(top, cell.count), 1);
  const cellW = 58, cellH = 52, gap = 6, pad = 8;
  const width = pad * 2 + cells.length * (cellW + gap) - gap;
  const height = cellH + 30;
  let svg = '<svg class="month-strip" viewBox="0 0 ' + width + " " + height +
    '" width="100%" height="' + height + '" xmlns="http://www.w3.org/2000/svg"' +
    ' role="img" aria-label="month timeline">';
  cells.forEach((cell, index) => {
    const x = pad + index * (cellW + gap);
    const heat = cell.count / max;
    const fill = cell.count > 0
      ? "rgba(74, 123, 166, " + (0.2 + 0.8 * heat).toFixed(3) + ")"
      : "#1a2129";
    const label = cell.label + " — " + cell.count + " record(s)" +
      (cell.closed ? " — closed" : "");
    svg += '<g class="month-cell" data-month="' + esc(cell.key) + '">' +
      '<rect x="' + x + '" y="6" width="' + cellW + '" height="' + cellH +
      '" rx="6" fill="' + fill + '"' +
      (cell.closed ? ' stroke="#e08585" stroke-dasharray="4 3"' : ' stroke="#2a333d"') +
      '><title>' + esc(label) + "</title></rect>" +
      '<text x="' + (x + cellW / 2) + '" y="' + (cellH - 6) +
      '" fill="#d7dee6" font-size="11" text-anchor="middle">' +
      esc(cell.label) + "</text>" +
      '<text x="' + (x + cellW / 2) + '" y="' + (cellH + 20) +
      '" fill="#8494a3" font-size="10" text-anchor="middle">' +
      esc(cell.count) + (cell.closed ? " ×" : "") + "</text>" +
      "</g>";
  });
  svg += "</svg>";
  return svg + '<p class="muted">click a month to filter the episode view to it</p>';
}

// The deterministic graph layout (explorer item 3): the RadialRings math of
// gpui-memory-view/src/layout.rs (artboard 02), ported closed-form -- no
// RNG, no simulation, no time input. The studio graph payload carries
// id/title only (no layer/kind/salience), so the ring index derives
// deterministically from the id-sorted node order (contiguous chunks of six
// rings) and the salience offset defaults to 0.5; every formula below is
// the crate's own (RADIAL_CENTER, RING_RADIUS, the per-ring angle spread,
// the 36%-toward-centre edge control, node_radius).
const GRAPH_VIEWBOX = [824, 690];
const GRAPH_CENTER = [412, 352];
const GRAPH_RING_RADIUS = [58, 100, 148, 196, 240, 282];

// id -> design-space position, deterministic: nodes sorted by id, each ring
// a contiguous chunk of that order (ring = floor(i * 6 / n)).
function graphLayout(nodes) {
  const sorted = nodes.slice().sort((a, b) => {
    const left = String(a.id), right = String(b.id);
    return left < right ? -1 : left > right ? 1 : 0;
  });
  const total = sorted.length;
  const positions = {};
  let index = 0;
  while (index < total) {
    const ring = Math.min(5, Math.floor((index * 6) / total));
    let end = index;
    while (end < total && Math.min(5, Math.floor((end * 6) / total)) === ring) {
      end += 1;
    }
    const size = end - index;
    const start = -90 + ring * 17;
    for (let slot = index; slot < end; slot++) {
      const angle = ((start + (slot - index) * 360 / size) * Math.PI) / 180;
      // layout.rs: r = ring + (0.5 - salience) * 6; the studio payload
      // carries no salience, so the offset is its 0.5 default (zero).
      const radius = GRAPH_RING_RADIUS[ring];
      positions[String(sorted[slot].id)] = {
        x: GRAPH_CENTER[0] + radius * Math.cos(angle),
        y: GRAPH_CENTER[1] + radius * Math.sin(angle),
      };
    }
    index = end;
  }
  return positions;
}

// The radial edge control (layout.rs edge_control, RadialRings): the control
// point is pulled 36% from the midpoint toward the centre.
function graphEdgeControl(from, to) {
  const midX = (from.x + to.x) / 2;
  const midY = (from.y + to.y) / 2;
  return {
    x: midX + (GRAPH_CENTER[0] - midX) * 0.36,
    y: midY + (GRAPH_CENTER[1] - midY) * 0.36,
  };
}

// Node radius encoding (layout.rs node_radius, RadialRings): salience drives
// the radius; the studio payload carries no salience, so callers pass the
// 0.5 default.
function graphNodeRadius(salience) {
  return 6.5 + salience * 9.0;
}

// The graph as inline SVG: nodes as circles, edges as quadratic curves with
// the radial control. Clicking a node opens its structured detail; hovering
// a node or edge shows its label. Coordinates are rounded to two decimals so
// the same payload always renders byte-identical markup.
function graphSvg(nodes, edges) {
  const positions = graphLayout(nodes);
  const round = (value) => Math.round(value * 100) / 100;
  const width = GRAPH_VIEWBOX[0], height = GRAPH_VIEWBOX[1];
  let svg = '<svg class="graph-svg" viewBox="0 0 ' + width + " " + height +
    '" width="100%" height="' + height + '" xmlns="http://www.w3.org/2000/svg"' +
    ' role="img" aria-label="memory graph">';
  for (const edge of edges) {
    const from = positions[String(edge.src)];
    const to = positions[String(edge.dst)];
    if (!from || !to) continue;
    const control = graphEdgeControl(from, to);
    const label = "edge: " + edge.src + " -> " + edge.dst +
      " | kind: " + edge.kind + " | weight: " + edge.weight;
    svg += '<path class="graph-edge" d="M ' + round(from.x) + " " +
      round(from.y) + " Q " + round(control.x) + " " + round(control.y) +
      " " + round(to.x) + " " + round(to.y) +
      '" fill="none" stroke="#4a7ba6" stroke-width="1.2"' +
      ' stroke-opacity="0.7"><title>' + esc(label) + "</title></path>";
  }
  for (const node of nodes) {
    const point = positions[String(node.id)];
    if (!point) continue;
    const label = "id: " + node.id + " | title: " + node.title;
    svg += '<circle class="graph-node" data-id="' + esc(node.id) +
      '" cx="' + round(point.x) + '" cy="' + round(point.y) +
      '" r="' + graphNodeRadius(0.5) + '" fill="#7fb0d8"' +
      ' stroke="#101418" stroke-width="1"><title>' + esc(label) +
      "</title></circle>";
  }
  svg += "</svg>";
  return svg;
}

// The admin plan-preview panel (item 6): what the selected apply op would
// change, rendered from the read-only preview route's payload. The preview
// never mutates (store_mutated: false); the confirmed apply is a separate
// admin POST.
function planPreviewPanel(plan) {
  if (plan.available === false) {
    return '<p class="muted">unavailable: ' + esc(plan.reason) + "</p>";
  }
  let html = '<div class="plan-preview"><h3>plan preview: ' + esc(plan.op) +
    "</h3>" + '<p class="muted">' + esc(plan.note) + "</p>" +
    "<h4>what would change</h4>" +
    table(["finding", "count"],
      Object.entries(plan.counts).map(([kind, count]) => ({ kind, count })),
      (row) => "<tr><td>" + esc(row.kind) + "</td><td>" + esc(row.count) +
        "</td></tr>");
  if (plan.duplicates && plan.duplicates.length) {
    html += "<h4>duplicates (cure would supersede)</h4>" +
      table(["winner", "suppressed", "similarity"], plan.duplicates,
        (row) => "<tr><td>" + esc(row.winner) + "</td><td>" +
          esc((row.suppressed || []).join(", ")) + "</td><td>" +
          esc(row.similarity) + "</td></tr>");
  }
  if (plan.low_retention && plan.low_retention.length) {
    html += "<h4>low retention (purge would quarantine)</h4>" +
      table(["id", "score"], plan.low_retention,
        (row) => "<tr><td>" + esc(row.id) + "</td><td>" + esc(row.score) +
          "</td></tr>");
  }
  if (plan.contradictions && plan.contradictions.length) {
    html += "<h4>contradictions</h4>" +
      table(["earlier", "later", "verdict", "relation"], plan.contradictions,
        (row) => "<tr><td>" + esc(row.earlier) + "</td><td>" + esc(row.later) +
          "</td><td>" + esc(row.verdict) + "</td><td>" + esc(row.relation) +
          "</td></tr>");
  }
  html += '<p class="muted">store_mutated: ' + esc(plan.store_mutated) +
    " -- the preview never mutates; confirm apply performs the admin POST" +
    "</p></div>";
  return html;
}

function contextResult(bundle) {
  let html = "<h3>token budget</h3>" + tokenBar(bundle.tokens_used, bundle.max_tokens);
  if (bundle.items.length) {
    html += "<h3>per-item token share</h3>" + table(
      ["id", "title", "tokens", "share"],
      bundle.items,
      (item) => {
        const pct = bundle.tokens_used > 0
          ? Math.round((item.tokens / bundle.tokens_used) * 100) : 0;
        return "<tr><td>" + esc(item.id) + "</td><td>" + esc(item.title) +
          "</td><td>" + esc(item.tokens) + "</td><td>" + pct + "%</td></tr>";
      });
  }
  html += "<h3>dropped (" + bundle.dropped.length + ")</h3>";
  html += bundle.dropped.length
    ? table(["id", "title"], bundle.dropped,
        (item) => "<tr><td>" + esc(item.id) + "</td><td>" + esc(item.title) + "</td></tr>")
    : '<p class="muted">none</p>';
  html += "<h3>assembled text</h3><pre>" + esc(bundle.text) + "</pre>" +
    "<h3>raw bundle</h3><pre>" + esc(JSON.stringify(bundle, null, 2)) + "</pre>";
  return html;
}

function esc(value) {
  return String(value === null || value === undefined ? "" : value)
    .replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

// The structured memory detail (explorer item 8): the episode payload's key
// fields as a table -- title, source, the scope mapping when the row carries
// one (kind/agent/project/user/visibility), tags, created/updated/valid_from,
// salience/valence, confidence/trust when present -- with the raw JSON kept
// behind a "raw" toggle so nothing is lost. The cross-links trace the memory
// to its provenance ledger entry and to the retrieval evidence ("why
// retrieved" pre-filled with a query built from the title and tags).
function detailPanel(memory) {
  const meta = (memory.metadata && typeof memory.metadata === "object")
    ? memory.metadata : {};
  const scope = (meta.scope && typeof meta.scope === "object") ? meta.scope : null;
  const fields = [["id", memory.id], ["title", memory.title],
    ["source", memory.source]];
  if (scope) {
    for (const key of ["kind", "agent", "project", "user", "visibility"]) {
      const value = scope[key];
      if (value !== undefined && value !== null && value !== "") {
        fields.push(["scope." + key, value]);
      }
    }
  }
  fields.push(["tags", (memory.tags || []).join(", ")]);
  fields.push(["created_at", memory.created_at]);
  fields.push(["updated_at", memory.updated_at]);
  fields.push(["valid_from", memory.valid_from]);
  fields.push(["salience", memory.salience]);
  fields.push(["valence", memory.valence]);
  for (const key of ["confidence", "trust"]) {
    const value = memory[key];
    if (value !== undefined && value !== null) fields.push([key, value]);
  }
  fields.push(["has_vector", memory.has_vector]);
  const rows = fields.map((pair) => "<tr><td>" + esc(pair[0]) + "</td><td>" +
    esc(pair[1]) + "</td></tr>").join("");
  const query = [memory.title].concat(memory.tags || [])
    .filter((part) => part !== undefined && part !== null &&
      String(part).trim()).join(" ");
  const provHref = "#/provenance/" + encodeURIComponent(memory.id);
  const whyHref = "#/why-retrieved/" + encodeURIComponent(query);
  return '<div class="detail-panel">' +
    "<h3>memory detail</h3>" +
    "<table><tbody>" + rows + "</tbody></table>" +
    '<div class="row">' +
    '<a class="detail-link" href="' + esc(provHref) + '">provenance ledger</a>' +
    '<a class="detail-link" href="' + esc(whyHref) + '">why retrieved</a>' +
    '<button id="detail-raw-toggle">raw</button>' +
    "</div>" +
    '<pre id="detail-raw" style="display:none">' +
    esc(JSON.stringify(memory, null, 2)) + "</pre>" +
    "</div>";
}

// The episode detail fetch: the existing read-only route, rendered through
// the structured panel; the "raw" toggle flips the raw JSON block.
async function showDetail(id) {
  const detail = main.querySelector("#detail");
  if (!detail) return;
  try {
    const memory = await api("/api/episodes/" + encodeURIComponent(id));
    detail.innerHTML = detailPanel(memory);
    const toggle = detail.querySelector("#detail-raw-toggle");
    const pre = detail.querySelector("#detail-raw");
    if (toggle && pre) {
      toggle.addEventListener("click", () => {
        pre.style.display = pre.style.display === "none" ? "block" : "none";
      });
    }
  } catch (error) {
    detail.innerHTML = '<p class="error">' + esc(error.message) + "</p>";
  }
}

async function api(path) {
  const response = await fetch(path);
  const payload = await response.json().catch(() => null);
  if (!response.ok) {
    throw new Error((payload && payload.error) || ("HTTP " + response.status));
  }
  return payload;
}

async function apiPost(path, body, token) {
  const response = await fetch(path, {
    method: "POST",
    headers: { "Content-Type": "application/json",
               "X-Rhizoma-Admin-Token": token },
    body: JSON.stringify(body)
  });
  const payload = await response.json().catch(() => null);
  if (!response.ok) {
    throw new Error((payload && payload.error) || ("HTTP " + response.status));
  }
  return payload;
}

function table(columns, rows, render) {
  if (!rows.length) return '<p class="muted">empty</p>';
  const head = columns.map((c) => "<th>" + esc(c) + "</th>").join("");
  const body = rows.map((row) => render(row)).join("");
  return "<table><thead><tr>" + head + "</tr></thead><tbody>" + body + "</tbody></table>";
}

const views = {
  async graph() {
    const graph = await api("/api/graph");
    // The table/graph toggle (explorer item 3): the deterministic SVG is the
    // default view; the two tables stay one click away, so nothing is lost.
    const toggle =
      '<div class="toolbar">' +
      '<button data-mode="graph"' + (graphMode === "graph" ? ' class="active"' : "") +
      ">graph</button>" +
      '<button data-mode="table"' + (graphMode === "table" ? ' class="active"' : "") +
      ">table</button>" +
      '<span class="muted">' + graph.nodes.length + " node(s), " +
      graph.edges.length + " edge(s)" +
      (graphMode === "graph"
        ? " &mdash; deterministic radial layout (layout.rs RadialRings)"
        : "") + "</span>" +
      "</div>";
    const tables =
      "<h3>nodes (" + graph.nodes.length + ")</h3>" +
      table(["id", "title"], graph.nodes,
        (n) => "<tr><td>" + esc(n.id) + "</td><td>" + esc(n.title) + "</td></tr>") +
      "<h3>edges (" + graph.edges.length + ")</h3>" +
      table(["src", "dst", "kind", "weight", "valid_from", "invalid_at"], graph.edges,
        (e) => "<tr><td>" + esc(e.src) + "</td><td>" + esc(e.dst) + "</td><td>" +
          esc(e.kind) + "</td><td>" + esc(e.weight) + "</td><td>" + esc(e.valid_from) +
          "</td><td>" + esc(e.invalid_at) + "</td></tr>");
    if (graphMode === "table") {
      return "<h2>memory graph</h2>" + toggle + tables;
    }
    return "<h2>memory graph</h2>" + toggle +
      graphSvg(graph.nodes, graph.edges) +
      '<p class="muted">click a node to inspect the full memory; hover a node or edge for its label</p>' +
      '<div id="detail"></div>';
  },
  async episodes() {
    const params = new URLSearchParams();
    params.set("limit", String(EP_LIMIT));
    if (epState.offset > 0) params.set("offset", String(epState.offset));
    if (epState.q) params.set("q", epState.q);
    if (epState.tag) params.set("tag", epState.tag);
    const episodes = await api("/api/episodes?" + params.toString());
    // The month filter (explorer item 3) is client-side over the loaded
    // page: the /api/episodes route and its JSON shape stay unchanged.
    const rows = epState.month
      ? episodes.filter((row) => monthKeyOf(row.created_at) === epState.month)
      : episodes;
    const html = table(
      ["id", "title", "source", "tags", "salience", "created_at"],
      rows,
      (row) => '<tr class="clickable" data-id="' + esc(row.id) + '"><td>' +
        esc(row.id) + "</td><td>" + esc(row.title) + "</td><td>" + esc(row.source) +
        "</td><td>" + esc((row.tags || []).join(", ")) + "</td><td>" +
        esc(row.salience) + "</td><td>" + esc(row.created_at) + "</td></tr>"
    );
    const monthChip = epState.month
      ? '<button id="ep-month-clear">month: ' + esc(epState.month) +
        " (" + rows.length + " shown) &mdash; clear</button>"
      : "";
    return "<h2>episode explorer</h2>" +
      '<div class="toolbar">' +
      '<input id="ep-q" placeholder="search title/content" size="24" value="' + esc(epState.q) + '">' +
      '<input id="ep-tag" placeholder="tag" size="10" value="' + esc(epState.tag) + '">' +
      '<button id="ep-search">search</button>' +
      '<button id="ep-prev"' + (epState.offset === 0 ? " disabled" : "") + ">prev</button>" +
      '<button id="ep-next"' + (episodes.length < EP_LIMIT ? " disabled" : "") + ">next</button>" +
      monthChip +
      '<span class="muted">' + rows.length + " shown (page limit " + EP_LIMIT + ")</span>" +
      "</div>" + html +
      '<p class="muted">click a row to inspect the full memory</p><div id="detail"></div>';
  },
  async timeline() {
    const [timeline, graph] = await Promise.all([
      api("/api/timeline"),
      api("/api/graph"),
    ]);
    // The closed-month marks (state.rs semantics): a month is closed when a
    // graph edge's invalid_at falls in it -- the existing read-only payload,
    // no new route. The strip buckets the timeline rows by created month.
    const closedKeys = new Set();
    for (const edge of graph.edges) {
      const key = monthKeyOf(edge.invalid_at);
      if (key) closedKeys.add(key);
    }
    const cells = monthBuckets(timeline, closedKeys);
    return "<h2>timeline</h2>" +
      "<h3>month strip</h3>" + timelineStrip(cells) +
      "<h3>memories</h3>" + table(
      ["created_at", "id", "title", "valid_from", "updated_at"],
      timeline,
      (row) => "<tr><td>" + esc(row.created_at) + "</td><td>" + esc(row.id) +
        "</td><td>" + esc(row.title) + "</td><td>" + esc(row.valid_from) +
        "</td><td>" + esc(row.updated_at) + "</td></tr>"
    );
  },
  async contradictions() {
    const entries = await api("/api/contradictions");
    return "<h2>contradictions</h2>" + table(
      ["id", "kind", "relation", "superseded_by", "weight"],
      entries,
      (entry) => "<tr><td>" + esc(entry.id) + "</td><td>" + esc(entry.kind) +
        "</td><td>" + esc(entry.relation) + "</td><td>" + esc(entry.superseded_by) +
        "</td><td>" + esc(entry.weight) + "</td></tr>"
    );
  },
  async provenance() {
    return "<h2>provenance</h2>" +
      '<div class="row"><input id="prov-id" placeholder="memory id">' +
      '<button id="prov-go">look up</button></div><div id="prov-result"></div>';
  },
  async context() {
    return "<h2>context inspector</h2>" +
      '<p class="muted">keyword matching over the stored text, not the full semantic pipeline: this preview may not match what build_context/smart_search would return.</p>' +
      '<div class="row"><input id="ctx-query" placeholder="query" size="40">' +
      '<input id="ctx-tokens" placeholder="max tokens" size="8" value="2000">' +
      '<button id="ctx-go">build preview</button></div><div id="ctx-result"></div>';
  },
  async backups() {
    const report = await api("/api/backups");
    return "<h2>backups</h2>" +
      '<p class="muted">directory: ' + esc(report.backups_dir) + "</p>" +
      table(["name", "size_bytes", "modified_at"], report.bundles,
        (bundle) => "<tr><td>" + esc(bundle.name) + "</td><td>" +
          esc(bundle.size_bytes) + "</td><td>" + esc(bundle.modified_at) + "</td></tr>") +
      '<h3>registry kinds</h3><p class="muted">' +
      esc(report.known_kinds.join(", ")) + "</p>";
  },
  async stats() {
    const stats = await api("/api/stats");
    return "<h2>retrieval stats</h2>" + table(
      ["key", "value"],
      Object.entries(stats),
      (pair) => "<tr><td>" + esc(pair[0]) + "</td><td>" + esc(pair[1]) + "</td></tr>"
    );
  },
  async "agent-network"() {
    const report = await api("/api/agent-network");
    if (!report.available) {
      return '<h2>agent network</h2><p class="muted">' + esc(report.reason) + "</p>";
    }
    const dist = (title, mapping) => "<h3>" + title + "</h3>" + table(
      ["value", "rows"],
      Object.entries(mapping).map(([value, count]) => ({ value, count })),
      (row) => "<tr><td>" + esc(row.value) + "</td><td>" + esc(row.count) + "</td></tr>"
    );
    let transactive = "";
    if (report.transactive) {
      transactive = "<h3>transactive memory (who knows what)</h3>" + table(
        ["owner", "memories", "topics", "titles"],
        report.transactive.owners,
        (owner) => "<tr><td>" + esc(owner.owner) + "</td><td>" +
          esc(owner.memories) + "</td><td>" + esc(owner.topics.join(", ")) +
          "</td><td>" + esc(owner.titles.join(", ")) + "</td></tr>"
      );
    }
    return "<h2>agent network</h2>" +
      '<p class="muted">' + report.rows_with_scope + " of " + report.rows +
      " stored row(s) carry scope metadata; " + report.rows_with_invalid_scope +
      " invalid</p>" +
      dist("kinds", report.kinds) + dist("agents", report.agents) +
      dist("projects", report.projects) + dist("users", report.users) +
      dist("visibility", report.visibility) + transactive;
  },
  async system() {
    const report = await api("/api/system");
    const server = report.server;
    return "<h2>system</h2>" +
      "<h3>store</h3>" + table(
        ["key", "value"],
        Object.entries(report.store),
        (pair) => "<tr><td>" + esc(pair[0]) + "</td><td>" + esc(pair[1]) + "</td></tr>"
      ) +
      "<h3>tables</h3>" + (report.tables.available
        ? '<p class="muted">' + esc(report.tables.names.join(", ")) + "</p>"
        : '<p class="muted">' + esc(report.tables.reason) + "</p>") +
      "<h3>backups and recovery</h3>" +
      '<p class="muted">' + esc(report.recovery.bundles) + " bundle(s); " +
      esc(report.recovery.note) + "</p>" +
      "<h3>server</h3>" + table(
        ["key", "value"],
        Object.entries(server),
        (pair) => "<tr><td>" + esc(pair[0]) + "</td><td>" +
          esc(Array.isArray(pair[1]) ? pair[1].join(", ") : pair[1]) + "</td></tr>"
      ) +
      "<h3>admin mode</h3>" + (report.admin && report.admin.enabled
        ? '<p class="muted">admin mode is ON for this session: the CLI printed a random token at startup; it is never stored or logged. Only the allowlisted mutations below are accepted with it (' + esc(report.admin.mutation_routes.join(", ")) + ").</p>" +
          '<div class="row"><input id="admin-token" type="password" placeholder="' + esc(report.admin.token_header) + '" size="32"></div>' +
          '<div class="row"><select id="admin-op">' +
            report.admin.apply_ops.map((op) => "<option>" + esc(op) + "</option>").join("") +
          '</select><button id="admin-preview">preview plan</button>' +
          '<button id="admin-apply" style="display:none">confirm apply</button></div>' +
          '<div id="admin-preview-result"></div>' +
          '<div class="row"><input id="admin-keys" placeholder="quarantine key to restore" size="32">' +
          '<button id="admin-restore">restore item</button></div>' +
          '<div id="admin-result"></div>'
        : '<p class="muted">admin mode is off: this server is the read-only inspector. The opt-in admin flag enables the allowlisted Gaia mutations (plan apply, quarantine restore) behind a per-session token; without it every write is refused.</p>');
  },
  async gaia() {
    const status = await api("/api/gaia/status");
    if (status.available === false) {
      return '<h2>gaia</h2><p class="muted">unavailable: ' + esc(status.reason) + "</p>";
    }
    let html = "<h2>gaia</h2>" +
      '<p class="muted">state dir: ' + esc(status.state_dir) + " &mdash; " +
      (status.exists ? "caretaker state present" : "caretaker has never run") + "</p>" +
      "<h3>status</h3>" + table(["key", "value"], [
        { key: "cursor", value: JSON.stringify(status.cursor) },
        { key: "last_run", value: status.last_run ? status.last_run.run_id : "" },
        { key: "footprint_bytes", value: status.footprint.total_bytes },
        { key: "quarantine_records", value: status.quarantine.records },
        { key: "lock_held", value: status.lock.held }
      ], (row) => "<tr><td>" + esc(row.key) + "</td><td>" + esc(row.value) + "</td></tr>");
    const review = await api("/api/gaia/review");
    html += "<h3>review findings (plan preview)</h3>";
    if (review.available) {
      html += '<p class="muted">findings over the bounded window; the pass never mutates the memory store (store_mutated: false) -- it advances the caretaker\\'s resumable cursor</p>' +
        table(["kind", "count"], Object.entries(review.counts).map(([kind, count]) => ({ kind, count })),
          (row) => "<tr><td>" + esc(row.kind) + "</td><td>" + esc(row.count) + "</td></tr>");
    } else {
      html += '<p class="muted">unavailable: ' + esc(review.reason) + "</p>";
    }
    const quarantine = await api("/api/gaia/quarantine");
    html += "<h3>quarantine</h3>";
    if (quarantine.available) {
      html += table(["key", "reason", "created_at", "expires_at", "restored_at", "restore"],
        quarantine.records,
        (row) => "<tr><td>" + esc(row.key) + "</td><td>" + esc(row.reason) + "</td><td>" +
          esc(row.created_at) + "</td><td>" + esc(row.expires_at) + "</td><td>" +
          esc(row.restored_at) + "</td><td>" +
          '<button class="quarantine-restore" data-key="' + esc(row.key) +
          '">restore</button></td></tr>');
      html += '<div id="quarantine-result"></div>';
    } else {
      html += '<p class="muted">unavailable: ' + esc(quarantine.reason) + "</p>";
    }
    const decisions = await api("/api/gaia/decisions");
    html += "<h3>decision history (bounded)</h3>";
    if (decisions.available) {
      html += '<p class="muted">' + esc(decisions.note) + "</p>" +
        table(["ts", "op", "target", "outcome", "detail"], decisions.entries,
          (row) => "<tr><td>" + esc(row.ts) + "</td><td>" + esc(row.op) + "</td><td>" +
            esc(row.target) + "</td><td>" + esc(row.outcome) + "</td><td>" +
            esc(JSON.stringify(row.detail)) + "</td></tr>") +
        "<h3>action timeline</h3>" + gaiaTimeline(decisions.entries);
    } else {
      html += '<p class="muted">unavailable: ' + esc(decisions.reason) + "</p>";
    }
    return html + "<h3>before/after comparison</h3>" +
      '<div class="row"><input id="cmp-key" placeholder="memory id" size="30">' +
      '<button id="cmp-go">compare</button></div><div id="cmp-result"></div>';
  },
  async "why-retrieved"() {
    return "<h2>why each memory is retrieved</h2>" +
      '<p class="muted">keyword matching over the stored text, not the full semantic pipeline: this explanation may not match what MCP smart_search would return.</p>' +
      '<div class="row"><input id="why-query" placeholder="query" size="40">' +
      '<button id="why-go">explain</button></div><div id="why-result"></div>';
  },
};

function bindView(name, saved, focus) {
  const seq = ++renderSeq;
  currentView = name;
  for (const button of nav.querySelectorAll("button")) {
    button.classList.toggle("active", button.dataset.view === name);
  }
  main.innerHTML = '<p class="muted">loading&hellip;</p>';
  views[name]().then((html) => {
    if (seq !== renderSeq) return;  // stale: a newer render superseded this one
    main.innerHTML = html;
    wireView(name, focus);
    if (focus && name === "episodes") showDetail(focus);
    restoreState(saved);
    stampUpdated();
  })
    .catch((error) => {
      if (seq !== renderSeq) return;
      main.innerHTML = '<p class="error">' + esc(error.message) + "</p>";
    });
}

function wireView(name, focus) {
  if (name === "episodes") {
    const qInput = main.querySelector("#ep-q");
    const tagInput = main.querySelector("#ep-tag");
    const apply = () => {
      epState = { q: qInput.value.trim(), tag: tagInput.value.trim(), offset: 0, month: "" };
      bindView("episodes");
    };
    main.querySelector("#ep-search").addEventListener("click", apply);
    qInput.addEventListener("keydown", (event) => { if (event.key === "Enter") apply(); });
    tagInput.addEventListener("keydown", (event) => { if (event.key === "Enter") apply(); });
    main.querySelector("#ep-prev").addEventListener("click", () => {
      epState = { q: epState.q, tag: epState.tag,
        offset: Math.max(0, epState.offset - EP_LIMIT), month: epState.month };
      bindView("episodes");
    });
    main.querySelector("#ep-next").addEventListener("click", () => {
      epState = { q: epState.q, tag: epState.tag, offset: epState.offset + EP_LIMIT,
        month: epState.month };
      bindView("episodes");
    });
    // The month chip (explorer item 3): clears the month filter the timeline
    // strip's bucket click set.
    const monthClear = main.querySelector("#ep-month-clear");
    if (monthClear) {
      monthClear.addEventListener("click", () => {
        epState = { q: epState.q, tag: epState.tag, offset: epState.offset, month: "" };
        bindView("episodes");
      });
    }
    for (const row of main.querySelectorAll("tr.clickable")) {
      row.addEventListener("click", () => {
        // The row deep-links through the hash (explorer item 8): the
        // hashchange router re-renders the view and opens the detail.
        const target = "#/episodes/" + encodeURIComponent(row.dataset.id);
        if (location.hash === target) {
          showDetail(row.dataset.id);
        } else {
          location.hash = target;
        }
      });
    }
  }
  if (name === "timeline") {
    // The month strip's cells (explorer item 3): a click filters the episode
    // view to that month -- the state carries the month and the hash router
    // opens the episodes view (a client-side filter over the loaded page;
    // the /api/episodes route stays unchanged).
    for (const cell of main.querySelectorAll(".month-cell")) {
      cell.addEventListener("click", () => {
        epState = { q: "", tag: "", offset: 0, month: cell.dataset.month };
        const target = "#/episodes";
        if (location.hash === target) {
          bindView("episodes");
        } else {
          location.hash = target;
        }
      });
    }
  }
  if (name === "graph") {
    // The table/graph toggle (explorer item 3): the mode survives re-renders
    // like the episode state.
    for (const button of main.querySelectorAll("button[data-mode]")) {
      button.addEventListener("click", () => {
        graphMode = button.dataset.mode;
        bindView("graph");
      });
    }
    // The node click opens the structured detail through the existing
    // showDetail seam over the read-only episode route.
    for (const node of main.querySelectorAll(".graph-node")) {
      node.addEventListener("click", () => {
        showDetail(node.dataset.id);
      });
    }
  }
  if (name === "provenance") {
    const lookup = async () => {
      const target = main.querySelector("#prov-result");
      const id = main.querySelector("#prov-id").value.trim();
      if (!id) return;
      try {
        const report = await api("/api/provenance/" + encodeURIComponent(id));
        target.innerHTML = "<pre>" + esc(JSON.stringify(report, null, 2)) + "</pre>";
      } catch (error) {
        target.innerHTML = '<p class="error">' + esc(error.message) + "</p>";
      }
    };
    main.querySelector("#prov-go").addEventListener("click", lookup);
    if (focus) {
      // The detail panel's cross-link: the ledger filtered by that id.
      main.querySelector("#prov-id").value = focus;
      lookup();
    }
  }
  if (name === "context") {
    main.querySelector("#ctx-go").addEventListener("click", async () => {
      const target = main.querySelector("#ctx-result");
      const query = main.querySelector("#ctx-query").value.trim();
      const tokens = parseInt(main.querySelector("#ctx-tokens").value, 10) || 2000;
      if (!query) return;
      try {
        const bundle = await api("/api/context?query=" + encodeURIComponent(query) +
          "&max_tokens=" + tokens);
        target.innerHTML = contextResult(bundle);
      } catch (error) {
        target.innerHTML = '<p class="error">' + esc(error.message) + "</p>";
      }
    });
  }
  if (name === "gaia") {
    main.querySelector("#cmp-go").addEventListener("click", async () => {
      const target = main.querySelector("#cmp-result");
      const key = main.querySelector("#cmp-key").value.trim();
      if (!key) return;
      try {
        const report = await api("/api/gaia/comparison?key=" + encodeURIComponent(key));
        target.innerHTML = "<pre>" + esc(JSON.stringify(report, null, 2)) + "</pre>";
      } catch (error) {
        target.innerHTML = '<p class="error">' + esc(error.message) + "</p>";
      }
    });
    // The quarantine restore buttons (item 6): the existing opt-in admin
    // restore route, behind a confirmation step; the token is read at
    // runtime (the system view's cached input or a prompt), never in source.
    for (const button of main.querySelectorAll(".quarantine-restore")) {
      button.addEventListener("click", async () => {
        const target = main.querySelector("#quarantine-result");
        const key = button.dataset.key;
        if (!confirm("restore quarantined item " + key + " back into the store?")) {
          return;
        }
        let token = adminTokenCache;
        const input = main.querySelector("#admin-token");
        if (input && input.value.trim()) token = input.value.trim();
        if (!token) token = (window.prompt("X-Rhizoma-Admin-Token:") || "").trim();
        if (!token) return;
        try {
          const report = await apiPost("/api/admin/gaia/restore", { keys: [key] }, token);
          adminTokenCache = token;
          target.innerHTML = "<pre>" + esc(JSON.stringify(report, null, 2)) + "</pre>";
        } catch (error) {
          if (/token/i.test(error.message)) adminTokenCache = "";
          target.innerHTML = '<p class="error">' + esc(error.message) + "</p>";
        }
      });
    }
  }
  if (name === "why-retrieved") {
    const explain = async () => {
      const target = main.querySelector("#why-result");
      const query = main.querySelector("#why-query").value.trim();
      if (!query) return;
      try {
        const report = await api("/api/retrieval-explain?query=" + encodeURIComponent(query));
        target.innerHTML = '<p class="muted">' + esc(report.disclosure) + "</p>" +
          '<p class="muted">' + esc(report.vector_disclosure) + "</p>" +
          '<p class="muted">store has vectors: ' + esc(report.has_vectors) +
          " &mdash; stage latency (ms): candidates " + esc(report.timing_ms.candidates) +
          ", scoring " + esc(report.timing_ms.scoring) +
          ", ranking " + esc(report.timing_ms.ranking) + "</p>" +
          table(["rank", "id", "title", "score", "score bar", "evidence", "scoring (ms)"], report.items,
            (item) => "<tr><td>" + esc(item.rank) + "</td><td>" + esc(item.id) + "</td><td>" +
              esc(item.title) + "</td><td>" + esc(item.score) + "</td><td>" +
              scoreBar(item.score_bar) + "</td><td>" +
              esc(item.evidence.map((e) => e.term + ":" + e.score +
                (e.in_title ? " (title)" : "") + (e.in_content ? " (content)" : "")).join(", ")) +
              "</td><td>" + esc(item.timing_ms.scoring) + "</td></tr>");
      } catch (error) {
        target.innerHTML = '<p class="error">' + esc(error.message) + "</p>";
      }
    };
    main.querySelector("#why-go").addEventListener("click", explain);
    if (focus) {
      // The detail panel's cross-link: the retrieval view pre-filled with
      // the query built from the episode's title/tags.
      main.querySelector("#why-query").value = focus;
      explain();
    }
  }
  if (name === "system") {
    // The admin token is typed at runtime (never in the source); the cache
    // lets the gaia view's quarantine restore buttons reuse it.
    const tokenInput = main.querySelector("#admin-token");
    if (tokenInput) {
      tokenInput.addEventListener("change", () => {
        adminTokenCache = tokenInput.value.trim();
      });
    }
    // The two-step apply (item 6): the preview button fetches the read-only
    // plan preview first; the confirm button (hidden until a preview
    // rendered) performs the admin POST apply.
    const preview = main.querySelector("#admin-preview");
    const apply = main.querySelector("#admin-apply");
    if (preview) {
      preview.addEventListener("click", async () => {
        const target = main.querySelector("#admin-preview-result");
        const op = main.querySelector("#admin-op").value;
        try {
          const plan = await api("/api/admin/gaia/preview?op=" + encodeURIComponent(op));
          target.innerHTML = planPreviewPanel(plan);
          if (apply) apply.style.display = "";
        } catch (error) {
          target.innerHTML = '<p class="error">' + esc(error.message) + "</p>";
          if (apply) apply.style.display = "none";
        }
      });
    }
    if (apply) {
      apply.addEventListener("click", async () => {
        const target = main.querySelector("#admin-result");
        const token = main.querySelector("#admin-token").value.trim();
        const op = main.querySelector("#admin-op").value;
        try {
          const report = await apiPost("/api/admin/gaia/apply", { op }, token);
          target.innerHTML = "<pre>" + esc(JSON.stringify(report, null, 2)) + "</pre>";
        } catch (error) {
          target.innerHTML = '<p class="error">' + esc(error.message) + "</p>";
        }
      });
      main.querySelector("#admin-restore").addEventListener("click", async () => {
        const target = main.querySelector("#admin-result");
        const token = main.querySelector("#admin-token").value.trim();
        const key = main.querySelector("#admin-keys").value.trim();
        if (!key) return;
        try {
          const report = await apiPost("/api/admin/gaia/restore", { keys: [key] }, token);
          target.innerHTML = "<pre>" + esc(JSON.stringify(report, null, 2)) + "</pre>";
        } catch (error) {
          target.innerHTML = '<p class="error">' + esc(error.message) + "</p>";
        }
      });
    }
  }
}

nav.addEventListener("click", (event) => {
  const button = event.target.closest("button[data-view]");
  if (button) {
    // A view navigation change stops live refresh: the timer never outlives
    // the view it re-renders (advisory R3-live-refresh).
    stopRefresh();
    // The nav deep-links through the hash (explorer item 8): the hashchange
    // router opens the view; a repeated click on the active view re-renders
    // it directly, since the hash does not change.
    const target = "#/" + button.dataset.view;
    if (location.hash === target) {
      bindView(button.dataset.view);
    } else {
      location.hash = target;
    }
  }
});

// The export button: downloads the rhizoma-view/1 document the exporter
// builds from the stored rows -- a read-only GET, stdlib JS only, no
// external assets.
const exportButton = document.getElementById("export-view");
if (exportButton) {
  exportButton.addEventListener("click", async () => {
    const stamp = document.getElementById("last-updated");
    try {
      const response = await fetch("/api/export/view");
      if (!response.ok) throw new Error("HTTP " + response.status);
      const text = await response.text();
      const blob = new Blob([text], { type: "application/json" });
      const url = URL.createObjectURL(blob);
      const link = document.createElement("a");
      link.href = url;
      link.download = "rhizoma-view-1.json";
      document.body.appendChild(link);
      link.click();
      link.remove();
      URL.revokeObjectURL(url);
      if (stamp) stamp.textContent = "export downloaded " + new Date().toLocaleTimeString();
    } catch (error) {
      if (stamp) stamp.textContent = "export failed: " + error.message;
    }
  });
}

// The live-refresh toggle: opt-in, default OFF. Checked, it re-renders the
// active view on an interval (preserving the input state); unchecked, the
// interval is cleared and nothing re-fetches.
const liveBox = document.getElementById("live-refresh");

// The timer lifecycle (advisory R3-live-refresh): the interval stops whenever
// the view it re-renders goes away -- a navigation change, a page hide, or the
// tab becoming hidden -- and the checkbox follows the real state, so a checked
// box always means a running timer.
function stopRefresh() {
  if (refreshTimer !== null) { clearInterval(refreshTimer); refreshTimer = null; }
  if (liveBox.checked) liveBox.checked = false;
}

liveBox.addEventListener("change", () => {
  if (refreshTimer !== null) { clearInterval(refreshTimer); refreshTimer = null; }
  if (liveBox.checked) {
    refreshTimer = setInterval(() => {
      // The refresh re-renders the active view and keeps the deep-linked
      // focus (an open episode detail, a provenance lookup, a retrieval
      // explanation) when the hash still names it.
      const route = hashRoute();
      bindView(currentView, captureState(),
        route.view === currentView ? route.focus : null);
    }, REFRESH_MS);
  }
});

// Pagehide / visibility teardown: a hidden or leaving page never keeps
// polling the loopback server.
window.addEventListener("pagehide", stopRefresh);
document.addEventListener("visibilitychange", () => {
  if (document.hidden) stopRefresh();
});

// Hash routing / deep-linking (explorer item 8): the nav buttons and the
// episode rows set location.hash ("#/episodes", "#/episodes/3",
// "#/timeline", "#/gaia", "#/provenance/<id>", "#/why-retrieved/<query>"),
// and on load and on hashchange the app opens the matching view. An empty
// or unknown hash falls back to the default view, so users who never use
// hashes keep the existing behavior.
function hashRoute() {
  let hash = location.hash;
  if (hash.startsWith("#/")) hash = hash.slice(2);
  else if (hash.startsWith("#")) hash = hash.slice(1);
  else return { view: null, focus: null };
  if (!hash) return { view: null, focus: null };
  const slash = hash.indexOf("/");
  const view = slash === -1 ? hash : hash.slice(0, slash);
  if (!views[view]) return { view: null, focus: null };
  let focus = null;
  if (slash !== -1) {
    const rest = hash.slice(slash + 1);
    try { focus = decodeURIComponent(rest); } catch (error) { focus = rest; }
  }
  return { view, focus };
}

function routeFromHash() {
  const route = hashRoute();
  // A hash navigation stops live refresh like any view change (R3).
  stopRefresh();
  bindView(route.view || "graph", null, route.focus);
}

window.addEventListener("hashchange", routeFromHash);
routeFromHash();
</script>
</body>
</html>
"""


def _make_handler(studio_data: Any):
    """The request-handler class bound to *studio_data* (the provider seam)."""

    class _Handler(BaseHTTPRequestHandler):
        server_version = "rhizoma-studio"
        sys_version = ""

        # -- response helpers ------------------------------------------------

        def _send(self, status: int, content_type: str, body: bytes) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _send_json(self, payload: Any, status: int = 200) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self._send(status, "application/json; charset=utf-8", body)

        def _send_html(self, html: str) -> None:
            self._send(200, "text/html; charset=utf-8", html.encode("utf-8"))

        def _refuse_write(self) -> None:
            # Read-only by construction: every write method is refused, and
            # the refusal names the one method the server answers.
            self.send_response(405)
            self.send_header("Allow", "GET")
            body = json.dumps(
                {"error": "studio is read-only: only GET is served"}
            ).encode("utf-8")
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        # -- the loopback client rule (audit-v020 S3) --------------------------

        def _loopback_client(self) -> bool:
            """True when the Host (and any Origin) header names a loopback host.

            The refusal is DNS-rebinding defence on every request: a browser
            page on another origin must not read or mutate the loopback tool
            by resolving its own hostname to 127.0.0.1.
            """
            host_header = self.headers.get("Host")
            if not host_header:
                return False
            value = host_header.strip()
            if value.startswith("["):
                end = value.find("]")
                if end == -1:
                    return False
                head = value[1:end]
                rest = value[end + 1 :]
                if rest and not (rest.startswith(":") and rest[1:].isdigit()):
                    return False
            elif ":" in value:
                head, _, port = value.rpartition(":")
                if port and not port.isdigit():
                    return False
            else:
                head = value
            if head.strip().lower() not in LOOPBACK_HOSTS:
                return False
            origin = self.headers.get("Origin")
            if origin is None:
                return True
            parsed = urllib.parse.urlsplit(origin)
            if parsed.scheme not in ("http", "https"):
                return False
            hostname = parsed.hostname
            return bool(hostname) and hostname.strip().lower() in LOOPBACK_HOSTS

        # -- routing ---------------------------------------------------------

        def do_GET(self) -> None:  # noqa: N802 (http.server's name)
            if not self._loopback_client():
                self._send_json({"error": LOOPBACK_CLIENT_ERROR}, status=403)
                return
            parsed = urllib.parse.urlsplit(self.path)
            path = parsed.path
            try:
                if path == "/":
                    self._send_html(INDEX_HTML)
                elif path == "/api/graph":
                    self._send_json(studio_data.graph())
                elif path == "/api/episodes":
                    self._episodes(parsed.query)
                elif path.startswith("/api/episodes/"):
                    self._episode(urllib.parse.unquote(path[len("/api/episodes/"):]))
                elif path == "/api/timeline":
                    self._send_json(studio_data.timeline())
                elif path == "/api/contradictions":
                    self._send_json(studio_data.contradictions())
                elif path.startswith("/api/provenance/"):
                    self._send_json(
                        studio_data.provenance(
                            urllib.parse.unquote(path[len("/api/provenance/"):])
                        )
                    )
                elif path == "/api/context":
                    self._context(parsed.query)
                elif path == "/api/backups":
                    self._send_json(studio_data.backups())
                elif path == "/api/stats":
                    self._send_json(studio_data.stats())
                elif path == "/api/agent-network":
                    self._send_json(studio_data.agent_network())
                elif path == "/api/system":
                    report = studio_data.system()
                    report["admin"] = _admin_report(self.server)
                    self._send_json(report)
                elif path == "/api/gaia/status":
                    self._send_json(studio_data.gaia_status())
                elif path == "/api/gaia/review":
                    self._send_json(studio_data.gaia_review())
                elif path == "/api/gaia/quarantine":
                    self._send_json(studio_data.gaia_quarantine())
                elif path == "/api/gaia/trace":
                    self._gaia_trace(parsed.query)
                elif path == "/api/gaia/decisions":
                    self._gaia_decisions(parsed.query)
                elif path == "/api/gaia/comparison":
                    self._gaia_comparison(parsed.query)
                elif path == "/api/admin/gaia/preview":
                    self._gaia_plan_preview(parsed.query)
                elif path == "/api/retrieval-explain":
                    self._retrieval_explain(parsed.query)
                elif path == "/api/export/view":
                    self._send_json(studio_data.export_view())
                else:
                    self._send_json({"error": f"no route: {path}"}, status=404)
            except GaiaError as exc:
                # A caretaker refusal (the single-flight lock, a budget, a
                # corrupt state) is data: a 409/500 naming it, never a crash.
                status = 409 if isinstance(exc, GaiaLockError) else 500
                self._send_json({"error": str(exc)}, status=status)
            except (ValueError, OSError) as exc:
                # A provider failure is data: a 500 naming it, never a crash.
                self._send_json({"error": str(exc)}, status=500)

        def _episode(self, id: str) -> None:
            if not id:
                self._send_json({"error": "missing episode id"}, status=404)
                return
            memory = studio_data.episode(id)
            if memory is None:
                self._send_json({"error": f"unknown episode: {id}"}, status=404)
                return
            self._send_json(memory)

        def _context(self, query_string: str) -> None:
            params = urllib.parse.parse_qs(query_string)
            query = (params.get("query") or [""])[0].strip()
            if not query:
                self._send_json({"error": "missing query"}, status=400)
                return
            raw_tokens = (params.get("max_tokens") or ["2000"])[0]
            try:
                max_tokens = int(raw_tokens)
            except ValueError:
                self._send_json(
                    {"error": f"max_tokens must be an integer, got {raw_tokens!r}"},
                    status=400,
                )
                return
            self._send_json(studio_data.context(query, max_tokens=max_tokens))

        def _episodes(self, query_string: str) -> None:
            """The bounded episode list: additive paging and filter params.

            ``limit``/``offset`` page the rows (bounded default so the route
            never returns the whole store unbounded); ``q``/``tag`` filter
            them. Every bound runs through the shared bounded-int /
            bounded-text helpers (advisory R2-002), so the guards are uniform
            and auditable; bad values are a 400 naming the parameter -- the
            read-only contract is untouched.
            """
            limit = self._bounded_int(
                query_string, "limit", DEFAULT_EPISODE_LIMIT, MAX_EPISODE_LIMIT
            )
            if limit is None:
                return
            offset = self._bounded_int(
                query_string, "offset", 0, MAX_EPISODE_OFFSET, minimum=0
            )
            if offset is None:
                return
            try:
                q = self._bounded_text(
                    query_string, "q", MAX_EPISODE_FILTER_LENGTH
                )
                tag = self._bounded_text(
                    query_string, "tag", MAX_EPISODE_FILTER_LENGTH
                )
            except ValueError as exc:
                self._send_json({"error": str(exc)}, status=400)
                return
            self._send_json(
                studio_data.episodes(
                    limit=limit, offset=offset, q=q or None, tag=tag or None
                )
            )

        def _bounded_int(
            self,
            query_string: str,
            name: str,
            default: int,
            maximum: int,
            minimum: int = 1,
        ) -> Optional[int]:
            """A bounded integer query parameter, or ``None`` after a 400.

            The one bounded-int path every route shares (advisory R2-002):
            *minimum* defaults to 1 (a page size), and the episode offset
            passes 0.
            """
            raw = (urllib.parse.parse_qs(query_string).get(name) or [str(default)])[0]
            try:
                value = int(raw)
            except ValueError:
                self._send_json(
                    {"error": f"{name} must be an integer, got {raw!r}"}, status=400
                )
                return None
            if value < minimum or value > maximum:
                self._send_json(
                    {"error": f"{name} must be within {minimum}..{maximum}, got {value}"},
                    status=400,
                )
                return None
            return value

        def _bounded_text(self, query_string: str, name: str, maximum: int) -> str:
            """A bounded filter string, or a loud ``ValueError`` naming the
            parameter.

            The one bounded-string path the route's filters share (advisory
            R2-002): the value is stripped, and an over-long value refuses
            with the exact message the route served before the fold.
            """
            value = (urllib.parse.parse_qs(query_string).get(name) or [""])[0].strip()
            if len(value) > maximum:
                raise ValueError(f"{name} is limited to {maximum} characters")
            return value

        def _gaia_trace(self, query_string: str) -> None:
            limit = self._bounded_int(query_string, "limit", 20, MAX_TRACE_LIMIT)
            if limit is None:
                return
            self._send_json(studio_data.gaia_trace(limit=limit))

        def _gaia_decisions(self, query_string: str) -> None:
            limit = self._bounded_int(query_string, "limit", 50, MAX_TRACE_LIMIT)
            if limit is None:
                return
            self._send_json(studio_data.gaia_decisions(limit=limit))

        def _gaia_plan_preview(self, query_string: str) -> None:
            """The read-only plan preview for the admin apply flow (item 6).

            A GET: the preview never mutates, so it stays on the read-only
            side of the contract (it reports the same findings the shipped
            ``/api/gaia/review`` serves); the apply itself stays the
            allowlisted admin POST behind the opt-in token.
            """
            op = (urllib.parse.parse_qs(query_string).get("op") or [""])[0]
            if op not in ADMIN_APPLY_OPS:
                self._send_json(
                    {"error": "op must be one of " + ", ".join(ADMIN_APPLY_OPS)
                              + f", got {op!r}"},
                    status=400,
                )
                return
            self._send_json(studio_data.gaia_plan_preview(op))

        def _gaia_comparison(self, query_string: str) -> None:
            key = (urllib.parse.parse_qs(query_string).get("key") or [""])[0]
            if not key.strip():
                self._send_json({"error": "missing key"}, status=400)
                return
            if len(key) > MAX_KEY_LENGTH:
                self._send_json(
                    {"error": f"key is limited to {MAX_KEY_LENGTH} characters"},
                    status=400,
                )
                return
            self._send_json(studio_data.gaia_comparison(key))

        def _retrieval_explain(self, query_string: str) -> None:
            params = urllib.parse.parse_qs(query_string)
            query = (params.get("query") or [""])[0].strip()
            if not query:
                self._send_json({"error": "missing query"}, status=400)
                return
            max_items = self._bounded_int(
                query_string, "max_items", DEFAULT_EXPLAIN_MAX_ITEMS,
                MAX_EXPLAIN_MAX_ITEMS,
            )
            if max_items is None:
                return
            self._send_json(
                studio_data.retrieval_explain(query, max_items=max_items)
            )

        # -- the opt-in admin mode (audit-v020 S3) ------------------------------

        def _admin_body(self) -> Dict[str, Any]:
            """The request body as a JSON object, strictly bounded."""
            length = self.headers.get("Content-Length")
            try:
                size = int(length or 0)
            except ValueError:
                raise ValueError(
                    "admin request Content-Length must be an integer"
                ) from None
            if size < 0 or size > MAX_ADMIN_BODY_BYTES:
                raise ValueError(
                    f"admin request body must be within 0..{MAX_ADMIN_BODY_BYTES} "
                    f"bytes, got {size}"
                )
            raw = self.rfile.read(size) if size > 0 else b""
            try:
                payload = json.loads(raw.decode("utf-8")) if raw else None
            except (ValueError, UnicodeDecodeError):
                raise ValueError("admin request body must be valid JSON") from None
            if not isinstance(payload, dict):
                raise ValueError("admin request body must be a JSON object")
            return payload

        def do_POST(self) -> None:  # noqa: N802 (http.server's name)
            if not self._loopback_client():
                self._send_json({"error": LOOPBACK_CLIENT_ERROR}, status=403)
                return
            admin = getattr(self.server, "admin", None)
            if admin is None:
                # Read-only by construction: every write method is refused.
                self._refuse_write()
                return
            provided = self.headers.get(ADMIN_TOKEN_HEADER)
            if not isinstance(provided, str) or not hmac.compare_digest(
                provided.encode("utf-8"), admin.token.encode("utf-8")
            ):
                self._send_json(
                    {"error": "admin mode requires the per-session token in "
                              "the " + ADMIN_TOKEN_HEADER + " header"},
                    status=403,
                )
                return
            path = urllib.parse.urlsplit(self.path).path
            if path not in ADMIN_MUTATION_ROUTES:
                self._send_json(
                    {"error": f"{path} is not an allowlisted admin mutation; "
                              "allowed: " + ", ".join(ADMIN_MUTATION_ROUTES)},
                    status=403,
                )
                return
            admin_gaia_fn = getattr(studio_data, "admin_gaia", None)
            try:
                if callable(admin_gaia_fn):
                    gaia = admin_gaia_fn()
                else:
                    gaia = getattr(studio_data, "gaia", None)
            except (ValueError, RuntimeError) as exc:
                # A misconfigured provider seam fails loudly (advisory A1),
                # never by aiming admin writes at a store nobody configured.
                self._send_json({"error": str(exc)}, status=500)
                return
            if gaia is None:
                self._send_json(
                    {"error": "the gaia caretaker is unavailable for this "
                              "studio session; admin mutations refuse"},
                    status=503,
                )
                return
            try:
                payload = self._admin_body()
            except ValueError as exc:
                self._send_json({"error": str(exc)}, status=400)
                return
            try:
                if path == "/api/admin/gaia/apply":
                    report = _admin_apply(gaia, payload)
                else:
                    report = _admin_restore(gaia, payload)
            except ValueError as exc:
                self._send_json({"error": str(exc)}, status=400)
            except GaiaLockError as exc:
                # The single-flight refusal: a live caretaker run holds it.
                self._send_json({"error": str(exc)}, status=409)
            except GaiaError as exc:
                self._send_json({"error": str(exc)}, status=500)
            else:
                self._send_json(report)

        # The read-only rule: every write method is refused with 405. The admin
        # mode adds exactly the two allowlisted POST mutations above; PUT,
        # DELETE and PATCH stay refused even with a valid token.
        do_PUT = _refuse_write  # noqa: N815 (http.server's name)
        do_DELETE = _refuse_write  # noqa: N815
        do_PATCH = _refuse_write  # noqa: N815

    return _Handler


def make_server(
    studio: Any,
    host: str = DEFAULT_HOST,
    port: int = DEFAULT_PORT,
    *,
    admin: bool = False,
    admin_token: Optional[str] = None,
):
    """The bound studio server, or a loud ``StudioError`` for a non-loopback host.

    The host is validated before a socket exists, so a refused host never
    binds. ``port=0`` lets the OS pick an ephemeral port (the tests' route);
    the bound port is readable from ``server_address[1]``.

    ``admin=True`` turns the opt-in admin mode on for this server session
    only: a per-session random token (``admin_token`` when stated, else
    generated) gates the allowlisted Gaia mutations, and without a valid
    token every mutating request is refused. The token is readable from
    ``httpd.admin.token`` -- the product CLI prints it at startup and never
    stores or logs it. Without ``admin`` the server keeps the read-only
    contract: every write method is refused with 405.
    """
    validate_host(host)
    family = socket.AF_INET6 if ":" in host else socket.AF_INET
    server_class = type(
        "_StudioServer",
        (ThreadingHTTPServer,),
        {
            "daemon_threads": True,
            "allow_reuse_address": True,
            "address_family": family,
        },
    )
    httpd = server_class((host, port), _make_handler(studio))
    httpd.admin = AdminMode(admin_token) if admin else None
    return httpd


def serve(
    studio: Any,
    host: str = DEFAULT_HOST,
    port: int = DEFAULT_PORT,
    *,
    admin: bool = False,
    admin_token: Optional[str] = None,
) -> int:
    """Bind, serve until interrupted, and return the exit code.

    *studio* is the data provider (``StudioData`` or any object with its read
    methods). The server runs until ``KeyboardInterrupt``; ``finally`` closes
    the listener, so a refused or interrupted run leaves no socket. The admin
    mode is opt-in here too; a caller that must print the token uses
    ``make_server`` directly (the product CLI's route), since the token is
    only readable from the bound server object.
    """
    httpd = make_server(
        studio, host=host, port=port, admin=admin, admin_token=admin_token
    )
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()
    return 0