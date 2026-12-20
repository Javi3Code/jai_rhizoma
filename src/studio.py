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

The seam: ``make_server``/``serve`` take a *data provider* -- any object with
the eleven read methods ``StudioData`` ships (``graph``, ``episodes``,
``episode``, ``timeline``, ``contradictions``, ``provenance``, ``context``,
``backups``, ``stats``, ``agent_network``, ``system``). Tests inject a fake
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

import json
import os
import socket
import sqlite3
import urllib.parse
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional

from candidate_store import keyword_score, normalize_scope
from contradiction import load_invalidations, resolve_invalidations_path
from context_builder import build_context
from local_store import SCHEMA_VERSION as STORE_SCHEMA_VERSION, TABLE_NAME
from memory_graph import MEMORY_GRAPH_FILENAME, resolve_memory_graph_path
from memory_transactive import (
    KnowsRecord,
    build_index,
    owners_for_scope_kind,
    scope_summary,
)
from rhizoma import load_provenance, note_terms

__all__ = [
    "DEFAULT_HOST",
    "DEFAULT_PORT",
    "DEFAULT_STORE_PATH",
    "LOOPBACK_HOSTS",
    "STORE_SCHEMA_VERSION",
    "StudioData",
    "StudioError",
    "SqliteStoreView",
    "make_server",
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


def _row_to_dict(row: tuple) -> Dict[str, Any]:
    """One ``observations`` row as the JSON shape the views serve."""
    return {
        "id": row[1],
        "title": row[2],
        "content": row[3],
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


class SqliteStoreView:
    """A read-only view over a ``LocalStore`` sqlite file.

    ``LocalStore`` ships no list API, so the studio reads the same file the
    store writes, ``mode=ro``, and reuses the store's own schema constants
    (``local_store.TABLE_NAME`` / ``SCHEMA_VERSION``) instead of restating
    them. An unknown schema version refuses loudly -- the shipped convention,
    never a silent empty. A missing file is empty and creates nothing: every
    operation opens the file read-only per call and never writes.
    """

    def __init__(self, path: Any) -> None:
        self._path = Path(str(path)).expanduser()

    @property
    def path(self) -> Path:
        return self._path

    def _connect(self) -> Optional[sqlite3.Connection]:
        """The read-only connection, or ``None`` when the file is missing."""
        if not self._path.is_file():
            return None
        conn = sqlite3.connect(
            f"file:{self._path.resolve()}?mode=ro", uri=True
        )
        version = conn.execute("PRAGMA user_version").fetchone()[0]
        if version != STORE_SCHEMA_VERSION:
            conn.close()
            raise ValueError(
                f"local store file {str(self._path)!r} has unsupported "
                f"version {version!r}; this build reads version "
                f"{STORE_SCHEMA_VERSION}"
            )
        return conn

    def rows(self) -> List[Dict[str, Any]]:
        """Every stored row, chronological by ``created_at`` then ``id``."""
        conn = self._connect()
        if conn is None:
            return []
        try:
            cursor = conn.execute(
                f"SELECT {_ROW_COLUMNS} FROM {TABLE_NAME}"
                " ORDER BY created_at, key"
            )
            return [_row_to_dict(row) for row in cursor.fetchall()]
        finally:
            conn.close()

    def row(self, id: Any) -> Optional[Dict[str, Any]]:
        """The row stored under *id*, or ``None``."""
        conn = self._connect()
        if conn is None:
            return None
        try:
            cursor = conn.execute(
                f"SELECT {_ROW_COLUMNS} FROM {TABLE_NAME} WHERE key = ?",
                (str(id),),
            )
            row = cursor.fetchone()
            return _row_to_dict(row) if row is not None else None
        finally:
            conn.close()

    def tables(self) -> Dict[str, Any]:
        """The table names in the store file, read-only; a missing file is
        ``{"available": False, "names": []}`` and creates nothing."""
        if not self._path.is_file():
            return {"available": False, "names": []}
        conn = self._connect()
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
        conn = self._connect()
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

    # -- the views ----------------------------------------------------------

    def episodes(self) -> List[Dict[str, Any]]:
        """The episode list: every stored row without its content."""
        return [
            {
                key: value
                for key, value in row.items()
                if key not in ("content", "metadata")
            }
            for row in self._store.rows()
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
        return {
            "query": query,
            "text": bundle.text,
            "items": bundle.items,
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
  .row { display: flex; gap: 0.5rem; align-items: center; margin-bottom: 0.75rem; }
</style>
</head>
<body>
<header>
  <h1>Rhizoma Studio</h1>
  <p>read-only local view over stored memory &mdash; loopback only, offline, GET only</p>
  <p>Studio is a read-only memory inspector: it cannot edit memories, resolve contradictions, restore backups, modify relations or agent memory.</p>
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
</nav>
<main id="view"><p class="muted">loading&hellip;</p></main>
<script>
"use strict";
const main = document.getElementById("view");
const nav = document.getElementById("nav");

function esc(value) {
  return String(value === null || value === undefined ? "" : value)
    .replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

async function api(path) {
  const response = await fetch(path);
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
    return (
      "<h2>memory graph</h2>" +
      "<h3>nodes (" + graph.nodes.length + ")</h3>" +
      table(["id", "title"], graph.nodes,
        (n) => "<tr><td>" + esc(n.id) + "</td><td>" + esc(n.title) + "</td></tr>") +
      "<h3>edges (" + graph.edges.length + ")</h3>" +
      table(["src", "dst", "kind", "weight", "valid_from", "invalid_at"], graph.edges,
        (e) => "<tr><td>" + esc(e.src) + "</td><td>" + esc(e.dst) + "</td><td>" +
          esc(e.kind) + "</td><td>" + esc(e.weight) + "</td><td>" + esc(e.valid_from) +
          "</td><td>" + esc(e.invalid_at) + "</td></tr>")
    );
  },
  async episodes() {
    const episodes = await api("/api/episodes");
    const html = table(
      ["id", "title", "source", "tags", "salience", "created_at"],
      episodes,
      (row) => '<tr class="clickable" data-id="' + esc(row.id) + '"><td>' +
        esc(row.id) + "</td><td>" + esc(row.title) + "</td><td>" + esc(row.source) +
        "</td><td>" + esc((row.tags || []).join(", ")) + "</td><td>" +
        esc(row.salience) + "</td><td>" + esc(row.created_at) + "</td></tr>"
    );
    return "<h2>episode explorer</h2>" + html +
      '<p class="muted">click a row to inspect the full memory</p><div id="detail"></div>';
  },
  async timeline() {
    const timeline = await api("/api/timeline");
    return "<h2>timeline</h2>" + table(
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
      return "<h2>agent network</h2><p class=\"muted\">" + esc(report.reason) + "</p>";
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
      );
  },
};

function bindView(name) {
  for (const button of nav.querySelectorAll("button")) {
    button.classList.toggle("active", button.dataset.view === name);
  }
  main.innerHTML = '<p class="muted">loading&hellip;</p>';
  views[name]().then((html) => { main.innerHTML = html; wireView(name); })
    .catch((error) => { main.innerHTML = '<p class="error">' + esc(error.message) + "</p>"; });
}

function wireView(name) {
  if (name === "episodes") {
    for (const row of main.querySelectorAll("tr.clickable")) {
      row.addEventListener("click", async () => {
        const detail = main.querySelector("#detail");
        try {
          const memory = await api("/api/episodes/" + encodeURIComponent(row.dataset.id));
          detail.innerHTML = "<h3>" + esc(memory.id) + "</h3><pre>" +
            esc(JSON.stringify(memory, null, 2)) + "</pre>";
        } catch (error) {
          detail.innerHTML = '<p class="error">' + esc(error.message) + "</p>";
        }
      });
    }
  }
  if (name === "provenance") {
    main.querySelector("#prov-go").addEventListener("click", async () => {
      const target = main.querySelector("#prov-result");
      const id = main.querySelector("#prov-id").value.trim();
      if (!id) return;
      try {
        const report = await api("/api/provenance/" + encodeURIComponent(id));
        target.innerHTML = "<pre>" + esc(JSON.stringify(report, null, 2)) + "</pre>";
      } catch (error) {
        target.innerHTML = '<p class="error">' + esc(error.message) + "</p>";
      }
    });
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
        target.innerHTML = "<p class='muted'>tokens_used " + bundle.tokens_used +
          " / " + bundle.max_tokens + " &mdash; " + bundle.items.length +
          " item(s), " + bundle.dropped.length + " dropped</p><pre>" +
          esc(bundle.text) + "</pre><pre>" + esc(JSON.stringify(bundle, null, 2)) + "</pre>";
      } catch (error) {
        target.innerHTML = '<p class="error">' + esc(error.message) + "</p>";
      }
    });
  }
}

nav.addEventListener("click", (event) => {
  const button = event.target.closest("button[data-view]");
  if (button) bindView(button.dataset.view);
});
bindView("graph");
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

        # -- routing ---------------------------------------------------------

        def do_GET(self) -> None:  # noqa: N802 (http.server's name)
            parsed = urllib.parse.urlsplit(self.path)
            path = parsed.path
            try:
                if path == "/":
                    self._send_html(INDEX_HTML)
                elif path == "/api/graph":
                    self._send_json(studio_data.graph())
                elif path == "/api/episodes":
                    self._send_json(studio_data.episodes())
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
                    self._send_json(studio_data.system())
                else:
                    self._send_json({"error": f"no route: {path}"}, status=404)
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

        # The read-only rule: every write method is refused with 405.
        do_POST = _refuse_write  # noqa: N815 (http.server's name)
        do_PUT = _refuse_write  # noqa: N815
        do_DELETE = _refuse_write  # noqa: N815
        do_PATCH = _refuse_write  # noqa: N815

    return _Handler


def make_server(studio: Any, host: str = DEFAULT_HOST, port: int = DEFAULT_PORT):
    """The bound studio server, or a loud ``StudioError`` for a non-loopback host.

    The host is validated before a socket exists, so a refused host never
    binds. ``port=0`` lets the OS pick an ephemeral port (the tests' route);
    the bound port is readable from ``server_address[1]``.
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
    return server_class((host, port), _make_handler(studio))


def serve(studio: Any, host: str = DEFAULT_HOST, port: int = DEFAULT_PORT) -> int:
    """Bind, serve until interrupted, and return the exit code.

    *studio* is the data provider (``StudioData`` or any object with its
    eleven read methods). The server runs until ``KeyboardInterrupt``;
    ``finally`` closes the listener, so a refused or interrupted run leaves
    no socket.
    """
    httpd = make_server(studio, host=host, port=port)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()
    return 0