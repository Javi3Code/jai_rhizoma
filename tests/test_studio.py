"""Rhizoma Studio: the read-only local web UI (audit backlog B4, S7).

Spec: ``odd/tasks/audit-backlog-impl.md`` S7 -- ``rhiz studio`` serves a
local web UI (stdlib only, loopback-bound, offline) over the existing stored
data: memory graph, episode explorer, timeline, contradictions, provenance,
context inspector, backups and retrieval stats. Read-only views over stored
data; no new storage format.

These tests pin the studio's contract, not the modules' (each keeps its own
suite):

* the host rule: only loopback hosts bind, non-loopback is refused before a
  socket exists;
* read-only methods: every endpoint answers GET, and POST/PUT/DELETE are
  refused with 405;
* each view's data provider through an injected fake store -- no SQLite and
  no network in those tests;
* the real sqlite store view against a seeded temp database;
* the CLI registration: ``studio`` in ``rhiz --help``, its flags documented,
  and the refusal exit codes (2 for a rejected option value, like the rest of
  the CLI).

The one end-to-end test binds an ephemeral port (0) on loopback and shuts the
server down in teardown; no test binds a fixed port.
"""

import json
import subprocess
import sys
import threading
import urllib.error
import urllib.request
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
SRC = REPO / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import rhizoma.surfaces.studio as studio  # noqa: E402

import rhizoma_cli  # noqa: E402
import memory_view_export  # noqa: E402
from memory_backup import create_backup, known_kinds  # noqa: E402
from memory_graph import MemoryGraph  # noqa: E402

# --- fixtures -----------------------------------------------------------------

ROWS = [
    {
        "id": "ep-1",
        "title": "Deployment",
        "content": "the product ships as a zero-dependency wheel",
        "source": "wiki",
        "tags": ["deploy"],
        "valid_from": "2026-01-01T00:00:00+00:00",
        "salience": 0.8,
        "valence": 0.1,
        "metadata": {"origin": "test"},
        "created_at": "2026-01-01T00:00:00+00:00",
        "updated_at": "2026-01-01T00:00:00+00:00",
        "has_vector": False,
    },
    {
        "id": "ep-2",
        "title": "Scaling",
        "content": "the scaling bench measures retrieval latency at size",
        "source": "wiki",
        "tags": [],
        "valid_from": None,
        "salience": 0.5,
        "valence": 0.0,
        "metadata": {},
        "created_at": "2026-02-01T00:00:00+00:00",
        "updated_at": "2026-02-01T00:00:00+00:00",
        "has_vector": True,
    },
]

STATS = {
    "path": "/fake/store.sqlite3",
    "present": True,
    "schema_version": 1,
    "size_bytes": 12345,
    "journal_mode": "wal",
    "foreign_keys": 1,
    "rows": 2,
    "vector_rows": 1,
}


class FakeStore:
    """The store seam's fake: the same surface ``SqliteStoreView`` ships,
    with canned data -- no SQLite, no files."""

    def __init__(self, rows=None, stats=None):
        self._rows = list(ROWS if rows is None else rows)
        self._stats = dict(STATS if stats is None else stats)

    def stats(self):
        return dict(self._stats)

    def rows(self, *, limit=None, offset=0, q=None, tag=None):
        rows = [dict(row) for row in self._rows]
        if q:
            needle = str(q).lower()
            rows = [
                row for row in rows
                if needle in str(row.get("title") or "").lower()
                or needle in str(row.get("content") or "").lower()
            ]
        if tag:
            rows = [row for row in rows if str(tag) in (row.get("tags") or [])]
        if offset:
            rows = rows[int(offset):]
        if limit is not None:
            rows = rows[: int(limit)]
        return rows

    def row(self, id):
        for row in self._rows:
            if str(row["id"]) == str(id):
                return dict(row)
        return None


def _data(tmp_path, **kwargs):
    """A ``StudioData`` over the fake store, with every sidecar path pointed
    at a missing file under ``tmp_path`` unless the test states one."""
    return studio.StudioData(
        store=FakeStore(rows=kwargs.get("rows")),
        store_path=tmp_path / "store.sqlite3",
        graph_path=kwargs.get("graph_path", tmp_path / "absent-graph.sqlite3"),
        invalidations_path=kwargs.get(
            "invalidations_path", tmp_path / "absent-invalidations.json"
        ),
        provenance_path=kwargs.get(
            "provenance_path", tmp_path / "absent-provenance.json"
        ),
        backups_dir=kwargs.get("backups_dir", tmp_path / "absent-backups"),
        backup_kinds=kwargs.get("backup_kinds"),
    )


# --- the host rule ----------------------------------------------------------------


def test_validate_host_accepts_loopback_variants():
    for host in ("127.0.0.1", "localhost", "::1"):
        assert studio.validate_host(host) == host


@pytest.mark.parametrize(
    "host", ["0.0.0.0", "192.168.1.10", "example.com", "", "127.0.0.2"]
)
def test_validate_host_refuses_non_loopback(host):
    with pytest.raises(studio.StudioError):
        studio.validate_host(host)


def test_make_server_refuses_non_loopback_before_binding():
    # The refusal happens before a socket exists: no server object, no port.
    with pytest.raises(studio.StudioError):
        studio.make_server(FakeStore(), host="0.0.0.0", port=0)


# --- the data provider, through the fake store -------------------------------------


def test_episodes_list_and_inspect(tmp_path):
    data = _data(tmp_path)
    episodes = data.episodes()
    assert [row["id"] for row in episodes] == ["ep-1", "ep-2"]
    assert episodes[0]["title"] == "Deployment"
    # The list view carries no content; the inspector does.
    assert "content" not in episodes[0]
    one = data.episode("ep-1")
    assert one["content"] == ROWS[0]["content"]
    assert one["metadata"] == {"origin": "test"}
    assert data.episode("nope") is None


def test_timeline_is_chronological_by_created_at(tmp_path):
    data = _data(tmp_path)
    timeline = data.timeline()
    assert [row["id"] for row in timeline] == ["ep-1", "ep-2"]
    for row in timeline:
        assert row["created_at"]
        assert "content" not in row


def test_graph_nodes_come_from_the_store_and_edges_from_the_sidecar(tmp_path):
    graph_path = tmp_path / "memory_graph.sqlite3"
    graph = MemoryGraph(graph_path)
    graph.add("ep-1", "ep-2", "mentions", weight=0.9)
    graph.close()
    data = _data(tmp_path, graph_path=graph_path)
    view = data.graph()
    assert [node["id"] for node in view["nodes"]] == ["ep-1", "ep-2"]
    assert len(view["edges"]) == 1
    edge = view["edges"][0]
    assert edge["src"] == "ep-1" and edge["dst"] == "ep-2"
    assert edge["kind"] == "mentions" and edge["weight"] == 0.9


def test_graph_without_a_sidecar_is_empty_edges_not_an_error(tmp_path):
    data = _data(tmp_path)
    view = data.graph()
    assert view["edges"] == []
    assert view["nodes"]


def test_contradictions_read_the_invalidation_sidecar(tmp_path):
    path = tmp_path / "invalidations.json"
    path.write_text(
        json.dumps(
            {
                "version": 1,
                "invalidations": [
                    {
                        "id": "ep-1",
                        "kind": "temporal_change",
                        "relation": "supersedes",
                        "superseded_by": "ep-2",
                        "weight": 1.0,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    data = _data(tmp_path, invalidations_path=path)
    entries = data.contradictions()
    assert len(entries) == 1
    assert entries[0]["id"] == "ep-1"
    assert entries[0]["kind"] == "temporal_change"


def test_contradictions_with_a_missing_sidecar_are_empty(tmp_path):
    assert _data(tmp_path).contradictions() == []


def test_provenance_filters_the_ledger_by_id(tmp_path):
    path = tmp_path / "provenance.json"
    path.write_text(
        json.dumps(
            {
                "version": 1,
                "provenance": [
                    {
                        "kind": "note",
                        "key": "note:ep-1",
                        "id": "ep-1",
                        "title": "Deployment",
                        "source": "wiki",
                        "recorded_at": "2026-01-01T00:00:00+00:00",
                    },
                    {
                        "kind": "note",
                        "key": "note:other",
                        "id": "other",
                        "title": "Other",
                        "source": "wiki",
                        "recorded_at": "2026-01-02T00:00:00+00:00",
                    },
                ],
            }
        ),
        encoding="utf-8",
    )
    data = _data(tmp_path, provenance_path=path)
    report = data.provenance("ep-1")
    assert report["id"] == "ep-1"
    assert [entry["id"] for entry in report["entries"]] == ["ep-1"]
    assert report["memory"]["title"] == "Deployment"
    missing = data.provenance("nobody")
    assert missing["entries"] == []
    assert missing["memory"] is None


def test_context_is_a_build_context_preview_over_the_stored_rows(tmp_path):
    data = _data(tmp_path)
    bundle = data.context("deployment wheel", max_tokens=200)
    assert bundle["max_tokens"] == 200
    assert bundle["tokens_used"] <= 200
    assert bundle["text"]
    ids = [item["id"] for item in bundle["items"]]
    assert "ep-1" in ids  # the lexically overlapping row leads
    assert bundle["query"] == "deployment wheel"


def test_backups_list_bundles_and_the_registry_kinds(tmp_path):
    backups_dir = tmp_path / "backups"
    backups_dir.mkdir()
    source = tmp_path / "invalidations.json"
    source.write_text('{"version": 1, "invalidations": []}', encoding="utf-8")
    create_backup(
        [source], backups_dir / "bundle.zip", created_at="2026-01-01T00:00:00+00:00"
    )
    # The registry is injected through the seam (the product CLI passes the
    # backup module's own kinds in); the view reports exactly what it is given.
    data = _data(tmp_path, backups_dir=backups_dir, backup_kinds=known_kinds())
    report = data.backups()
    assert [bundle["name"] for bundle in report["bundles"]] == ["bundle.zip"]
    assert report["bundles"][0]["size_bytes"] > 0
    assert report["known_kinds"] == list(known_kinds())
    assert "rerank" in report["known_kinds"]
    assert "invalidations" in report["known_kinds"]


def test_backups_without_an_injected_registry_report_none(tmp_path):
    # The studio module stays inert about the backup module: a bare provider
    # reports an empty registry rather than a restated copy.
    assert _data(tmp_path).backups()["known_kinds"] == []


def test_backups_with_a_missing_directory_are_empty(tmp_path):
    report = _data(tmp_path).backups()
    assert report["bundles"] == []


def test_stats_pass_through_the_store(tmp_path):
    assert _data(tmp_path).stats() == STATS


# --- the agent network and system readouts (audit 2026-12, T4/S5) -------------------

SCOPED_ROWS = [
    {
        "id": "ep-1",
        "title": "Deployment",
        "content": "the product ships as a zero-dependency wheel",
        "source": "wiki",
        "tags": ["deploy"],
        "valid_from": None,
        "salience": 0.8,
        "valence": 0.1,
        "metadata": {
            "scope": {
                "kind": "agent",
                "agent": "atlas",
                "project": "jai",
                "visibility": "private",
            }
        },
        "created_at": "2026-01-01T00:00:00+00:00",
        "updated_at": "2026-01-01T00:00:00+00:00",
        "has_vector": False,
    },
    {
        "id": "ep-2",
        "title": "Scaling",
        "content": "the scaling bench measures retrieval latency at size",
        "source": "wiki",
        "tags": [],
        "valid_from": None,
        "salience": 0.5,
        "valence": 0.0,
        "metadata": {
            "scope": {
                "kind": "project",
                "agent": "atlas",
                "user": "javitxy",
                "visibility": "shared",
            }
        },
        "created_at": "2026-02-01T00:00:00+00:00",
        "updated_at": "2026-02-01T00:00:00+00:00",
        "has_vector": True,
    },
    {
        "id": "ep-3",
        "title": "Unscoped",
        "content": "a row with no scope metadata at all",
        "source": "wiki",
        "tags": [],
        "valid_from": None,
        "salience": 0.2,
        "valence": 0.0,
        "metadata": {"origin": "test"},
        "created_at": "2026-03-01T00:00:00+00:00",
        "updated_at": "2026-03-01T00:00:00+00:00",
        "has_vector": False,
    },
]


def test_agent_network_reports_unavailable_when_rows_carry_no_scope_metadata(
    tmp_path,
):
    # The shipped default rows carry no scope metadata: the readout says so
    # honestly instead of inventing an agent network.
    report = _data(tmp_path).agent_network()
    assert report["available"] is False
    assert report["reason"]
    assert report["rows"] == 2
    assert report["rows_with_scope"] == 0
    assert report["agents"] == {}
    assert report["transactive"] is None


def test_agent_network_aggregates_scope_metadata_and_transactive_memory(tmp_path):
    report = _data(tmp_path, rows=SCOPED_ROWS).agent_network()
    assert report["available"] is True
    assert report["reason"] is None
    assert report["rows"] == 3
    assert report["rows_with_scope"] == 2
    assert report["agents"] == {"atlas": 2}
    assert report["projects"] == {"jai": 1}
    assert report["users"] == {"javitxy": 1}
    assert report["visibility"] == {"private": 1, "shared": 1}
    assert report["kinds"] == {"agent": 1, "project": 1}
    # Transactive memory: the agent-owned rows are the who-knows-what facts.
    transactive = report["transactive"]
    assert transactive is not None
    owners = {owner["owner"] for owner in transactive["owners"]}
    assert owners == {"atlas"}
    atlas = next(owner for owner in transactive["owners"] if owner["owner"] == "atlas")
    assert atlas["memories"] == 2
    assert "deploy" in atlas["topics"]
    assert "Deployment" in atlas["titles"]
    summary = {row["scope_kind"]: row for row in transactive["scope_summary"]}
    assert summary["agent"]["owners"] == ["atlas"]


def test_agent_network_counts_invalid_scope_rows_honestly(tmp_path):
    bad = dict(SCOPED_ROWS[0])
    bad["id"] = "ep-bad"
    bad["metadata"] = {"scope": {"kind": "bogus-kind"}}
    report = _data(tmp_path, rows=[bad]).agent_network()
    assert report["available"] is False
    assert report["rows_with_invalid_scope"] == 1
    assert report["rows_with_scope"] == 0


def test_system_readout_shape_without_table_support(tmp_path):
    # A store without a ``tables()`` method: the readout reports the absence
    # honestly, and never exposes environment variables or credentials.
    report = _data(tmp_path).system()
    assert report["store"]["path"] == STATS["path"]
    assert report["store"]["rows"] == 2
    assert report["tables"]["available"] is False
    assert report["tables"]["reason"]
    assert report["backups"]["bundles"] == []
    assert report["recovery"]["bundles"] == 0
    assert report["recovery"]["note"]
    server = report["server"]
    assert server["host"] in studio.LOOPBACK_HOSTS
    assert server["bind"] == "loopback only"
    assert server["methods"] == ["GET"]
    assert server["read_only"] is True
    assert set(server["write_methods_refused"]) == {"POST", "PUT", "DELETE", "PATCH"}
    assert server["stdlib_only"] is True
    assert server["network"] == "none"
    # No environment leakage: the readout carries only store/backup/server data.
    blob = json.dumps(report)
    assert "RHIZOMA_" not in blob
    assert "os.environ" not in blob


def test_system_tables_come_from_the_store_view(tmp_path):
    db = tmp_path / "store.sqlite3"
    _seed_store_db(db)
    view = studio.SqliteStoreView(db)
    report = studio.StudioData(store=view, store_path=db).system()
    assert report["tables"]["available"] is True
    assert report["tables"]["names"] == ["observations"]
    missing = studio.SqliteStoreView(tmp_path / "absent.sqlite3")
    assert missing.tables() == {"available": False, "names": []}


# --- the honest disclosure (audit 2026-12, T4/S5) ------------------------------------


def test_index_html_states_the_read_only_limits(tmp_path):
    html = studio.INDEX_HTML
    assert "read-only memory inspector" in html
    assert (
        "cannot edit memories, resolve contradictions, restore backups, "
        "modify relations or agent memory"
    ) in html


def test_context_view_states_the_keyword_limit(tmp_path):
    html = studio.INDEX_HTML
    assert "keyword matching over the stored text" in html
    assert "not the full semantic pipeline" in html
    assert "build_context" in html and "smart_search" in html


def test_readme_studio_section_states_the_limits():
    """The README carries the short studio description: a read-only local
    web UI, loopback only, opt-in --admin. The detailed studio limits are
    pinned against studio.INDEX_HTML above; the README keeps the one-line
    form, so this test pins exactly what the README documents."""
    readme = (REPO / "README.md").read_text(encoding="utf-8")
    assert "studio" in readme, "README must mention the studio command"
    assert "read-only local web UI" in readme, (
        "README must describe the studio as a read-only local web UI"
    )
    assert "loopback only" in readme, (
        "README must state the studio binds loopback only"
    )
    assert "opt-in `--admin`" in readme, (
        "README must state the studio admin surface is opt-in"
    )


# --- the real sqlite store view ------------------------------------------------------


def _seed_store_db(path):
    """A temp database in the store's documented shape, seeded directly."""
    import sqlite3

    conn = sqlite3.connect(path)
    conn.execute(
        "CREATE TABLE observations ("
        " key TEXT PRIMARY KEY NOT NULL, id TEXT NOT NULL, title TEXT NOT NULL,"
        " content TEXT NOT NULL, source TEXT NOT NULL DEFAULT '',"
        " tags TEXT NOT NULL, valid_from TEXT, salience REAL NOT NULL DEFAULT 0.0,"
        " valence REAL NOT NULL DEFAULT 0.0, metadata TEXT NOT NULL DEFAULT '{}',"
        " vector BLOB, created_at TEXT NOT NULL, updated_at TEXT NOT NULL)"
    )
    conn.execute(f"PRAGMA user_version={studio.STORE_SCHEMA_VERSION}")
    conn.execute(
        "INSERT INTO observations (key, id, title, content, source, tags,"
        " valid_from, salience, valence, metadata, vector, created_at, updated_at)"
        " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (
            "ep-1", "ep-1", "Deployment", "the product ships", "wiki", '["deploy"]',
            "2026-01-01T00:00:00+00:00", 0.8, 0.1, '{"origin": "test"}', None,
            "2026-01-01T00:00:00+00:00", "2026-01-01T00:00:00+00:00",
        ),
    )
    conn.commit()
    conn.close()


def test_sqlite_store_view_reads_rows_and_stats(tmp_path):
    db = tmp_path / "store.sqlite3"
    _seed_store_db(db)
    view = studio.SqliteStoreView(db)
    rows = view.rows()
    assert len(rows) == 1
    assert rows[0]["id"] == "ep-1"
    assert rows[0]["content"] == "the product ships"
    assert rows[0]["tags"] == ["deploy"]
    assert rows[0]["has_vector"] is False
    one = view.row("ep-1")
    assert one["title"] == "Deployment"
    assert view.row("nope") is None
    stats = view.stats()
    assert stats["present"] is True
    assert stats["rows"] == 1
    assert stats["schema_version"] == studio.STORE_SCHEMA_VERSION


def test_sqlite_store_view_on_a_missing_file_is_empty_not_created(tmp_path):
    db = tmp_path / "absent.sqlite3"
    view = studio.SqliteStoreView(db)
    assert view.rows() == []
    assert view.row("ep-1") is None
    stats = view.stats()
    assert stats["present"] is False
    assert stats["rows"] == 0
    assert not db.exists()  # read-only: a missing store creates nothing


def test_sqlite_store_view_refuses_an_unknown_schema_version(tmp_path):
    db = tmp_path / "store.sqlite3"
    _seed_store_db(db)
    import sqlite3

    conn = sqlite3.connect(db)
    conn.execute("PRAGMA user_version=99")
    conn.commit()
    conn.close()
    view = studio.SqliteStoreView(db)
    with pytest.raises(ValueError, match="unsupported version"):
        view.rows()


# --- the HTTP layer, end to end on an ephemeral port --------------------------------


def _serve(data):
    """Bind on loopback port 0 and serve in a daemon thread."""
    httpd = studio.make_server(data, host="127.0.0.1", port=0)
    port = httpd.server_address[1]
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    return httpd, port


def _get(port, path):
    with urllib.request.urlopen(f"http://127.0.0.1:{port}{path}", timeout=5) as resp:
        return resp.status, resp.headers.get("Content-Type", ""), resp.read()


def _request_method(port, path, method):
    request = urllib.request.Request(
        f"http://127.0.0.1:{port}{path}", method=method, data=b""
    )
    try:
        with urllib.request.urlopen(request, timeout=5) as resp:
            return resp.status, resp.read()
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read()


def test_server_serves_the_page_and_the_read_only_endpoints(tmp_path):
    data = _data(tmp_path)
    httpd, port = _serve(data)
    try:
        status, content_type, body = _get(port, "/")
        assert status == 200
        assert "text/html" in content_type
        assert b"<html" in body.lower()
        # No network assets: the page is self-contained.
        assert b"http://" not in body.replace(b"http://www.w3.org", b"")

        status, _, body = _get(port, "/api/episodes")
        assert status == 200
        assert [row["id"] for row in json.loads(body)] == ["ep-1", "ep-2"]

        status, _, body = _get(port, "/api/episodes/ep-1")
        assert status == 200
        assert json.loads(body)["title"] == "Deployment"

        status, _, body = _get(port, "/api/graph")
        assert status == 200
        assert json.loads(body)["nodes"]

        status, _, body = _get(port, "/api/timeline")
        assert status == 200
        assert json.loads(body)[0]["id"] == "ep-1"

        status, _, body = _get(port, "/api/contradictions")
        assert status == 200
        assert json.loads(body) == []

        status, _, body = _get(port, "/api/provenance/ep-1")
        assert status == 200
        assert json.loads(body)["id"] == "ep-1"

        status, _, body = _get(port, "/api/backups")
        assert status == 200
        assert json.loads(body)["bundles"] == []

        status, _, body = _get(port, "/api/stats")
        assert status == 200
        assert json.loads(body)["rows"] == 2

        status, _, body = _get(port, "/api/context?query=deployment&max_tokens=100")
        assert status == 200
        bundle = json.loads(body)
        assert bundle["max_tokens"] == 100
        assert bundle["tokens_used"] <= 100

        status, _, body = _get(port, "/api/agent-network")
        assert status == 200
        network = json.loads(body)
        assert network["available"] is False
        assert network["reason"]

        status, _, body = _get(port, "/api/system")
        assert status == 200
        system = json.loads(body)
        assert system["server"]["methods"] == ["GET"]
        assert system["store"]["rows"] == 2
    finally:
        httpd.shutdown()
        httpd.server_close()


def test_server_serves_the_new_readouts_with_scope_metadata(tmp_path):
    data = _data(tmp_path, rows=SCOPED_ROWS)
    httpd, port = _serve(data)
    try:
        status, _, body = _get(port, "/api/agent-network")
        assert status == 200
        network = json.loads(body)
        assert network["available"] is True
        assert network["agents"] == {"atlas": 2}
        assert network["transactive"]["owners"][0]["owner"] == "atlas"
    finally:
        httpd.shutdown()
        httpd.server_close()


def test_server_refuses_writing_methods_on_the_new_routes(tmp_path):
    httpd, port = _serve(_data(tmp_path))
    try:
        for method in ("POST", "PUT", "DELETE", "PATCH"):
            for path in ("/api/agent-network", "/api/system"):
                status, _body = _request_method(port, path, method)
                assert status == 405, (method, path)
    finally:
        httpd.shutdown()
        httpd.server_close()


def test_server_refuses_writing_methods(tmp_path):
    httpd, port = _serve(_data(tmp_path))
    try:
        for method in ("POST", "PUT", "DELETE", "PATCH"):
            status, _body = _request_method(port, "/api/episodes", method)
            assert status == 405, method
            # The refusal names the one method the server answers.
            status, _, body = _get(port, "/api/episodes")
            assert status == 200
    finally:
        httpd.shutdown()
        httpd.server_close()


def test_server_refuses_writing_methods_on_every_route(tmp_path):
    """The read-only rule is route-independent: every route -- the shipped
    views, the new readouts, and an unknown one -- refuses POST/PUT/DELETE/
    PATCH with 405 before routing. This pins the 405 surface so a future
    route addition cannot quietly grow a write path (audit S5)."""
    routes = (
        "/",
        "/api/graph",
        "/api/episodes",
        "/api/episodes/ep-1",
        "/api/timeline",
        "/api/contradictions",
        "/api/provenance/ep-1",
        "/api/context?query=deployment",
        "/api/backups",
        "/api/stats",
        "/api/agent-network",
        "/api/system",
        "/api/nope",
    )
    httpd, port = _serve(_data(tmp_path))
    try:
        for method in ("POST", "PUT", "DELETE", "PATCH"):
            for path in routes:
                status, body = _request_method(port, path, method)
                assert status == 405, (method, path)
                # The refusal names the read-only rule, never a route error.
                assert json.loads(body)["error"]
    finally:
        httpd.shutdown()
        httpd.server_close()


def test_server_unknown_route_and_missing_query_are_json_errors(tmp_path):
    httpd, port = _serve(_data(tmp_path))
    try:
        try:
            _get(port, "/api/nope")
            assert False, "expected a 404"
        except urllib.error.HTTPError as exc:
            assert exc.code == 404
            assert json.loads(exc.read())["error"]
        try:
            _get(port, "/api/context")
            assert False, "expected a 400"
        except urllib.error.HTTPError as exc:
            assert exc.code == 400
            assert json.loads(exc.read())["error"]
    finally:
        httpd.shutdown()
        httpd.server_close()


# --- the CLI registration -------------------------------------------------------------


def _run(argv):
    import contextlib
    import io

    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = rhizoma_cli.main(list(argv))
    return code, out.getvalue(), err.getvalue()


def test_studio_is_registered_and_documented():
    code, out, err = _run(["--help"])
    assert code == 0
    assert "studio" in out
    code, out, err = _run(["studio", "--help"])
    assert code == 0
    for flag in ("--port", "--host", "--db"):
        assert flag in out


def test_studio_refuses_a_non_loopback_host_with_exit_2():
    code, out, err = _run(["studio", "--host", "0.0.0.0"])
    assert code == 2
    assert out == ""
    assert "loopback" in err.lower()


def test_studio_refuses_an_out_of_range_port_with_exit_2():
    code, out, err = _run(["studio", "--port", "99999"])
    assert code == 2
    assert out == ""
    assert "port" in err.lower()


def test_studio_refuses_a_non_integer_port_with_exit_2():
    code, out, err = _run(["studio", "--port", "not-a-port"])
    assert code == 2
    assert out == ""


# --- opt-in inertness -------------------------------------------------------------------


def test_studio_stays_off_the_default_retrieval_path():
    """Opt-in: the default retrieval path never pulls studio in.

    studio is the explicit read-only inspector (audit backlog B4/S7), and
    rhizoma_cli imports it lazily inside `rhiz studio` only -- nothing on the
    default path may reference it (tests/test_memory_transactive.py exempts it
    from the memory_transactive inertness pin for exactly this reason).
    """
    code = (
        "import sys\n"
        f"sys.path.insert(0, {str(SRC)!r})\n"
        "import rhizoma_core\n"
        "assert 'rhizoma.surfaces.studio' not in sys.modules, 'studio leaked into the default path'\n"
        "import rhizoma\n"
        "assert 'rhizoma.surfaces.studio' not in sys.modules, 'studio leaked into the default path'\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=False
    )
    assert proc.returncode == 0, proc.stderr

# --- the control center: gaia visibility, opt-in admin mode, explanations (audit-v020 T3, S3) ---
#
# The S3 contract: read-only Gaia visibility over the real caretaker state,
# an opt-in admin mode (per-session random token, never default) whose ONLY
# mutations are the allowlisted Gaia plan apply and quarantine restore, a
# before/after comparison, decision visualization, and a retrieval
# explanation that discloses the keyword-only parity limit. Every read
# surface reports "unavailable" honestly when no Gaia state exists; no
# endpoint ever leaks the admin token, environment variables or credentials.

def _observations():
    from memory_stack import Observation

    return [
        Observation(
            id="ep-old",
            title="Old note",
            content="an obsolete note from long ago that retention no longer keeps",
            source="wiki",
            valid_from="2020-01-01T00:00:00+00:00",
            salience=0.0,
        ),
        Observation(
            id="ep-fresh",
            title="Fresh note",
            content="a current note with high salience",
            source="wiki",
            valid_from="2026-12-01T00:00:00+00:00",
            salience=0.9,
        ),
        Observation(
            id="ep-dup-a",
            title="Dup",
            content="identical duplicated content for the dedup pass",
            source="wiki",
            valid_from="2026-12-01T00:00:00+00:00",
            salience=0.7,
        ),
        Observation(
            id="ep-dup-b",
            title="Dup",
            content="identical duplicated content for the dedup pass",
            source="wiki",
            valid_from="2026-12-02T00:00:00+00:00",
            salience=0.6,
        ),
    ]


def _real_provider(tmp_path):
    """``(store, engine, data)``: a real LocalStore, a real Gaia caretaker and
    a ``StudioData`` reading them -- the shipped modules, no fakes."""
    from gaia import Gaia, GaiaConfig
    from local_store import LocalStore

    store = LocalStore(tmp_path / "store.sqlite3")
    store.write(_observations())
    engine = Gaia(store, config=GaiaConfig(state_dir=str(tmp_path / "gaia-state")))
    data = studio.StudioData(
        store=studio.SqliteStoreView(store.path),
        store_path=store.path,
        graph_path=tmp_path / "absent-graph.sqlite3",
        invalidations_path=tmp_path / "absent-invalidations.json",
        provenance_path=tmp_path / "absent-provenance.json",
        backups_dir=tmp_path / "absent-backups",
        gaia=engine,
    )
    return store, engine, data


def _serve_admin(data, token=None):
    """Bind an admin-mode server on loopback port 0 in a daemon thread."""
    httpd = studio.make_server(
        data, host="127.0.0.1", port=0, admin=True, admin_token=token
    )
    port = httpd.server_address[1]
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    return httpd, port


def _raw_request(port, method, path, headers=None, body=None):
    """A request whose Host/Origin headers the test states exactly.

    ``http.client`` adds its own loopback Host only when the caller did not
    state one, so a non-loopback Host test really sends the stated header.
    """
    import http.client

    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    try:
        hdrs = dict(headers or {})
        payload = None
        if body is not None:
            hdrs.setdefault("Content-Type", "application/json")
            payload = body.encode("utf-8")
        conn.request(method, path, body=payload, headers=hdrs)
        resp = conn.getresponse()
        raw = resp.read()
        try:
            payload = json.loads(raw.decode("utf-8"))
        except ValueError:
            payload = None
        return resp.status, payload
    finally:
        conn.close()


# -- the retrieval explanation ------------------------------------------------------


def test_retrieval_explain_ranks_by_keyword_evidence_and_discloses_keyword_only(tmp_path):
    data = _data(tmp_path)
    report = data.retrieval_explain("deployment wheel")
    assert report["path"] == "keyword-only"
    assert "keyword" in report["disclosure"]
    assert "smart_search" in report["disclosure"]
    assert "semantic" in report["disclosure"]
    assert report["terms"] == ["deployment", "wheel"]
    assert report["matched"] == 1
    item = report["items"][0]
    assert item["rank"] == 1
    assert item["id"] == "ep-1"
    assert item["title"] == "Deployment"
    assert item["score"] == 2.0  # one title hit + one content hit, the SQL's own math
    matched = {entry["term"]: entry for entry in item["matched_terms"]}
    assert matched["deployment"]["in_title"] is True
    assert matched["deployment"]["in_content"] is False
    assert matched["wheel"]["in_title"] is False
    assert matched["wheel"]["in_content"] is True
    # The explanation is slim evidence: no content copies beyond the store views.
    assert "content" not in item
    assert report["capped"] is False


def test_retrieval_explain_validates_the_cap(tmp_path):
    data = _data(tmp_path)
    with pytest.raises(ValueError):
        data.retrieval_explain("deployment", max_items=0)
    with pytest.raises(ValueError):
        data.retrieval_explain("deployment", max_items=101)
    with pytest.raises(ValueError):
        data.retrieval_explain("")
    report = data.retrieval_explain("note", max_items=1)
    assert report["returned"] <= 1


# -- the gaia read views: honest unavailability -------------------------------------


def test_gaia_views_are_unavailable_without_a_caretaker_and_create_nothing(tmp_path):
    data = _data(tmp_path)  # no gaia configured
    for report in (
        data.gaia_status(),
        data.gaia_review(),
        data.gaia_quarantine(),
        data.gaia_trace(),
        data.gaia_decisions(),
        data.gaia_comparison("ep-1"),
    ):
        assert report["available"] is False
        assert report["reason"]
    # A read request never creates the caretaker state -- and never creates
    # anything else either: the fake store writes nothing.
    assert not (tmp_path / "gaia-state").exists()
    assert list(tmp_path.iterdir()) == []


def test_gaia_views_report_unavailable_when_the_state_dir_is_missing(tmp_path):
    from gaia import Gaia, GaiaConfig
    from local_store import LocalStore

    store = LocalStore(tmp_path / "store.sqlite3")
    engine = Gaia(store, config=GaiaConfig(state_dir=str(tmp_path / "gaia-state")))
    data = studio.StudioData(
        store=studio.SqliteStoreView(store.path),
        store_path=store.path,
        graph_path=tmp_path / "absent-graph.sqlite3",
        invalidations_path=tmp_path / "absent-invalidations.json",
        provenance_path=tmp_path / "absent-provenance.json",
        backups_dir=tmp_path / "absent-backups",
        gaia=engine,
    )
    # Gaia has never run: the state dir does not exist. The status readout is
    # honest about it; the action views refuse to create state from a read.
    status = data.gaia_status()
    assert status["exists"] is False
    for report in (data.gaia_review(), data.gaia_quarantine(), data.gaia_trace()):
        assert report["available"] is False
        assert "never run" in report["reason"] or "state directory" in report["reason"]
    assert not (tmp_path / "gaia-state").exists()


def test_gaia_views_read_real_caretaker_state(tmp_path):
    store, engine, data = _real_provider(tmp_path)
    engine.purge()  # the old low-retention note lands in quarantine
    quarantine = data.gaia_quarantine()
    assert quarantine["available"] is True
    keys = [record["key"] for record in quarantine["records"]]
    assert "ep-old" in keys
    record = next(r for r in quarantine["records"] if r["key"] == "ep-old")
    assert record["reason"] == "retention-low"
    assert record["expires_at"]
    # The listing carries no memory content copies.
    assert "content" not in record
    assert "observation" not in record

    trace = data.gaia_trace(limit=10)
    assert trace["available"] is True
    ops = {(entry["op"], entry.get("target")) for entry in trace["entries"]}
    assert ("purge", "ep-old") in ops

    status = data.gaia_status()
    assert status["available"] is True
    assert status["counters"]["purged"] == 1

    decisions = data.gaia_decisions(limit=10)
    assert decisions["available"] is True
    assert decisions["note"]
    blob = json.dumps(decisions)
    assert "observation" not in blob  # decision reasons only, never content copies
    assert "obsolete note" not in blob


def test_gaia_comparison_shows_before_and_after(tmp_path):
    store, engine, data = _real_provider(tmp_path)
    before_state = engine.purge()
    assert before_state["counts"]["quarantined"] == 1

    comparison = data.gaia_comparison("ep-old")
    assert comparison["available"] is True
    assert comparison["key"] == "ep-old"
    assert comparison["found"] is True
    assert comparison["before"]["content"] == (
        "an obsolete note from long ago that retention no longer keeps"
    )
    assert comparison["quarantine"]["reason"] == "retention-low"
    assert comparison["quarantine"]["restored_at"] is None

    # A key gaia never acted on: found only when the row is stored.
    untouched = data.gaia_comparison("ep-fresh")
    assert untouched["found"] is False
    assert untouched["after"] is not None
    with pytest.raises(ValueError):
        data.gaia_comparison("")


def test_gaia_review_gates_on_an_existing_state_dir_and_reports_findings(tmp_path):
    store, engine, data = _real_provider(tmp_path)
    engine.purge()  # the state dir now exists
    review = data.gaia_review()
    assert review["available"] is True
    assert review["store_mutated"] is False
    assert "duplicates" in review
    assert "counts" in review
    # The duplicate pair is a finding of the review pass.
    assert review["counts"]["duplicates"] >= 1


# -- the opt-in admin mode -------------------------------------------------------------


def test_admin_mutation_routes_are_405_without_admin_mode(tmp_path):
    httpd, port = _serve(_data(tmp_path))
    try:
        for path in ("/api/admin/gaia/apply", "/api/admin/gaia/restore"):
            status, payload = _raw_request(port, "POST", path, body='{"op": "cure"}')
            assert status == 405, (path, status)
            assert payload["error"]
    finally:
        httpd.shutdown()
        httpd.server_close()


def test_admin_mode_requires_the_per_session_token(tmp_path):
    store, engine, data = _real_provider(tmp_path)
    httpd, port = _serve_admin(data)
    token = httpd.admin.token
    assert token  # a per-session random token exists
    try:
        # Missing token: refused, and nothing was written.
        status, payload = _raw_request(
            port, "POST", "/api/admin/gaia/apply", body='{"op": "cure"}'
        )
        assert status == 403
        assert "token" in payload["error"].lower()
        # Wrong token: refused the same way.
        status, _payload = _raw_request(
            port,
            "POST",
            "/api/admin/gaia/apply",
            headers={"X-Rhizoma-Admin-Token": "wrong-token"},
            body='{"op": "cure"}',
        )
        assert status == 403
        # A valid token on a non-allowlisted route: refused, allowlist named.
        status, payload = _raw_request(
            port,
            "POST",
            "/api/admin/gaia/restore",
            headers={"X-Rhizoma-Admin-Token": token},
            body='{"keys": ["nope"]}',
        )
        # restore IS allowlisted, so this one reaches gaia and reports unknown.
        assert status == 200
        status, payload = _raw_request(
            port,
            "POST",
            "/api/episodes",
            headers={"X-Rhizoma-Admin-Token": token},
            body="{}",
        )
        assert status == 403
        assert "allowlist" in payload["error"].lower() or "not an allowlisted" in payload["error"].lower()
        # The store and the caretaker state are unchanged by every refusal.
        assert store.stats().rows == 4
        assert not engine.trace_file.exists()
    finally:
        httpd.shutdown()
        httpd.server_close()


def test_admin_mode_rejects_non_loopback_host_and_origin(tmp_path):
    store, engine, data = _real_provider(tmp_path)
    httpd, port = _serve_admin(data)
    token = httpd.admin.token
    try:
        # A non-loopback Host: refused even for the tokenless case and with a
        # valid token alike.
        status, _payload = _raw_request(
            port, "GET", "/api/stats", headers={"Host": "evil.example.com"}
        )
        assert status == 403
        status, _payload = _raw_request(
            port,
            "POST",
            "/api/admin/gaia/apply",
            headers={"Host": "evil.example.com", "X-Rhizoma-Admin-Token": token},
            body='{"op": "cure"}',
        )
        assert status == 403
        # A non-loopback Origin: refused.
        status, _payload = _raw_request(
            port,
            "POST",
            "/api/admin/gaia/apply",
            headers={"Origin": "http://evil.example.com", "X-Rhizoma-Admin-Token": token},
            body='{"op": "cure"}',
        )
        assert status == 403
        # A loopback Host/Origin: accepted (the loopback rule, not a refusal).
        status, payload = _raw_request(
            port,
            "POST",
            "/api/admin/gaia/apply",
            headers={"Host": "localhost:8765", "X-Rhizoma-Admin-Token": token},
            body='{"op": "cure"}',
        )
        assert status == 200
        assert payload["op"] == "cure"
    finally:
        httpd.shutdown()
        httpd.server_close()


def test_admin_apply_plan_through_http_validates_strictly(tmp_path):
    store, engine, data = _real_provider(tmp_path)
    httpd, port = _serve_admin(data)
    token = httpd.admin.token
    try:
        headers = {"X-Rhizoma-Admin-Token": token}
        # A non-allowlisted op: 400, and nothing applied.
        status, payload = _raw_request(
            port, "POST", "/api/admin/gaia/apply", headers=headers, body='{"op": "expire"}'
        )
        assert status == 400
        assert payload["error"]
        # Malformed JSON: 400.
        status, _payload = _raw_request(
            port, "POST", "/api/admin/gaia/apply", headers=headers, body="not json"
        )
        assert status == 400
        # A missing op: 400.
        status, _payload = _raw_request(
            port, "POST", "/api/admin/gaia/apply", headers=headers, body='{}'
        )
        assert status == 400
        # The allowlisted apply: the purge op quarantines through gaia's guards.
        status, payload = _raw_request(
            port, "POST", "/api/admin/gaia/apply", headers=headers, body='{"op": "purge"}'
        )
        assert status == 200
        assert payload["op"] == "purge"
        assert payload["counts"]["quarantined"] == 1
        # The decision is recorded in the caretaker's bounded trace.
        ops = [entry["op"] for entry in engine.trace(limit=50)["entries"]]
        assert "purge" in ops
    finally:
        httpd.shutdown()
        httpd.server_close()


def test_admin_restore_through_http_restores_and_records_the_decision(tmp_path):
    store, engine, data = _real_provider(tmp_path)
    purge_report = engine.purge()  # ep-old quarantined
    # LocalStore offers delete: purge physically removes the quarantined row.
    assert [entry["deleted"] for entry in purge_report["quarantined"]] == [True]
    assert store.read("ep-old") == ()

    httpd, port = _serve_admin(data)
    token = httpd.admin.token
    try:
        headers = {"X-Rhizoma-Admin-Token": token}
        status, payload = _raw_request(
            port,
            "POST",
            "/api/admin/gaia/restore",
            headers=headers,
            body='{"keys": ["ep-old"]}',
        )
        assert status == 200
        assert payload["restored"] == ["ep-old"]
        # The row is really back through gaia: the quarantine payload was
        # rewritten and the pre-purge observation is stored again.
        row = store.read("ep-old")[0]
        assert row.content == "an obsolete note from long ago that retention no longer keeps"
        # The decision is recorded: the quarantine record and the trace.
        records = engine._quarantine_records()
        record = next(r for _, r in records if r["key"] == "ep-old")
        assert record["restored_at"] is not None
        ops = {(entry["op"], entry.get("target")) for entry in engine.trace(limit=50)["entries"]}
        assert ("restore", "ep-old") in ops
        assert engine.status()["counters"]["restored"] == 1

        # Strict input validation: bad keys refuse with 400 and change nothing.
        for bad in ('{"keys": []}', '{"keys": "ep-old"}', '{"keys": [""]}',
                    '{"keys": ["a/b"]}', '{"keys": [1]}'):
            status, _payload = _raw_request(
                port, "POST", "/api/admin/gaia/restore", headers=headers, body=bad
            )
            assert status == 400, bad
        # An unknown key is reported honestly, not silently.
        status, payload = _raw_request(
            port, "POST", "/api/admin/gaia/restore", headers=headers,
            body='{"keys": ["nobody"]}',
        )
        assert status == 200
        assert payload["unknown"] == ["nobody"]
    finally:
        httpd.shutdown()
        httpd.server_close()


def test_admin_without_gaia_refuses_mutations(tmp_path):
    httpd, port = _serve_admin(_data(tmp_path))
    token = httpd.admin.token
    try:
        for path, body in (
            ("/api/admin/gaia/apply", '{"op": "cure"}'),
            ("/api/admin/gaia/restore", '{"keys": ["ep-1"]}'),
        ):
            status, payload = _raw_request(
                port, "POST", path, headers={"X-Rhizoma-Admin-Token": token}, body=body
            )
            assert status == 503
            assert "unavailable" in payload["error"].lower()
    finally:
        httpd.shutdown()
        httpd.server_close()


# -- the new read endpoints over HTTP ---------------------------------------------------


def test_gaia_and_explain_endpoints_over_http(tmp_path):
    store, engine, data = _real_provider(tmp_path)
    purge_report = engine.purge()
    # LocalStore offers delete: the quarantined row is physically removed.
    assert [entry["deleted"] for entry in purge_report["quarantined"]] == [True]
    assert store.read("ep-old") == ()
    httpd, port = _serve(data)
    try:
        status, payload = _raw_request(port, "GET", "/api/gaia/status")
        assert status == 200
        assert payload["available"] is True
        assert payload["counters"]["purged"] == 1

        status, payload = _raw_request(port, "GET", "/api/gaia/review")
        assert status == 200
        assert payload["available"] is True

        status, payload = _raw_request(port, "GET", "/api/gaia/quarantine")
        assert status == 200
        assert payload["available"] is True
        assert payload["count"] == 1

        status, payload = _raw_request(port, "GET", "/api/gaia/trace?limit=5")
        assert status == 200
        assert payload["entry_count"] <= 5

        status, _payload = _raw_request(port, "GET", "/api/gaia/trace?limit=0")
        assert status == 400

        status, payload = _raw_request(port, "GET", "/api/gaia/decisions")
        assert status == 200
        assert payload["available"] is True

        status, payload = _raw_request(port, "GET", "/api/gaia/comparison?key=ep-old")
        assert status == 200
        assert payload["found"] is True
        assert payload["before"]["content"]

        status, _payload = _raw_request(port, "GET", "/api/gaia/comparison")
        assert status == 400

        status, payload = _raw_request(port, "GET", "/api/retrieval-explain?query=obsolete")
        assert status == 200
        assert payload["path"] == "keyword-only"
        # ep-old -- the only "obsolete" content -- was physically purged, so
        # the keyword search honestly finds nothing.
        assert payload["items"] == []
        assert "smart_search" in payload["disclosure"]

        status, _payload = _raw_request(port, "GET", "/api/retrieval-explain")
        assert status == 400
    finally:
        httpd.shutdown()
        httpd.server_close()


def test_gaia_endpoints_report_unavailable_over_http_without_state(tmp_path):
    httpd, port = _serve(_data(tmp_path))  # no gaia configured
    try:
        for path in (
            "/api/gaia/status",
            "/api/gaia/review",
            "/api/gaia/quarantine",
            "/api/gaia/trace",
            "/api/gaia/decisions",
            "/api/gaia/comparison?key=ep-1",
        ):
            status, payload = _raw_request(port, "GET", path)
            assert status == 200, path  # honest data, never a crash
            assert payload["available"] is False
            assert payload["reason"]
    finally:
        httpd.shutdown()
        httpd.server_close()


def test_admin_token_and_secrets_never_leak_in_get_responses(tmp_path):
    store, engine, data = _real_provider(tmp_path)
    engine.purge()
    httpd, port = _serve_admin(data)
    token = httpd.admin.token
    try:
        for path in (
            "/",
            "/api/system",
            "/api/gaia/status",
            "/api/gaia/review",
            "/api/gaia/quarantine",
            "/api/gaia/trace",
            "/api/gaia/decisions",
            "/api/gaia/comparison?key=ep-old",
            "/api/retrieval-explain?query=obsolete",
            "/api/stats",
            "/api/agent-network",
        ):
            status, raw = _raw_request(port, "GET", path)
            if path == "/":
                assert status == 200
                continue
            assert status == 200, path
            blob = json.dumps(raw)
            assert token not in blob, path
            assert "RHIZOMA_" not in blob, path
            assert "os.environ" not in blob, path
        # The system readout discloses the admin mode without the token.
        status, system = _raw_request(port, "GET", "/api/system")
        assert system["admin"]["enabled"] is True
        assert system["admin"]["token_header"] == "X-Rhizoma-Admin-Token"
        assert "/api/admin/gaia/apply" in system["admin"]["mutation_routes"]
        assert token not in json.dumps(system["admin"])
    finally:
        httpd.shutdown()
        httpd.server_close()


def test_index_html_states_the_admin_mode_limits():
    html = studio.INDEX_HTML
    assert "X-Rhizoma-Admin-Token" in html
    assert "opt-in" in html.lower()
    # The read-only default disclosure stays verbatim.
    assert "read-only memory inspector" in html


# --- advisory A1: admin_gaia() must never fall back to the default store ----------
#
# A custom provider seam could inject a caretaker whose store exposes no
# ``.path``; rebuilding the thread-bound engine must then fail loudly, never
# aim admin writes at the default store nobody configured. The tests pin the
# default store's location under a monkeypatched HOME, so a regression that
# re-introduces the fallback would write there -- and these tests fail.

class _PathlessStore:
    """A caretaker store seam without ``.path`` -- the shape A1 names."""

    def observations(self):
        return []

    def read(self, key):
        return ()

    def write(self, items):
        return 0


def _pathless_provider(tmp_path, monkeypatch):
    """A ``StudioData`` over an injected Gaia engine whose store has no path.

    HOME points at a temp directory: if the code ever falls back to
    ``DEFAULT_STORE_PATH``, that write target lands under ``tmp_path`` where
    the assertions can see it.
    """
    from gaia import Gaia, GaiaConfig

    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    engine = Gaia(
        _PathlessStore(),
        config=GaiaConfig(state_dir=str(tmp_path / "gaia-state")),
    )
    return studio.StudioData(
        store=FakeStore(rows=[]),
        store_path=tmp_path / "store.sqlite3",
        graph_path=tmp_path / "absent-graph.sqlite3",
        invalidations_path=tmp_path / "absent-invalidations.json",
        provenance_path=tmp_path / "absent-provenance.json",
        backups_dir=tmp_path / "absent-backups",
        gaia=engine,
    )


def test_admin_gaia_refuses_a_store_without_a_path_instead_of_falling_back(
    tmp_path, monkeypatch
):
    data = _pathless_provider(tmp_path, monkeypatch)
    with pytest.raises((ValueError, RuntimeError)) as excinfo:
        data.admin_gaia()
    # The refusal names the missing store path -- a clear, reportable error.
    assert "path" in str(excinfo.value).lower()
    # No fallback write target was created: the default store stays untouched.
    assert not (tmp_path / "home" / ".local").exists()


def test_admin_write_fails_loudly_when_the_caretaker_store_has_no_path(
    tmp_path, monkeypatch
):
    data = _pathless_provider(tmp_path, monkeypatch)
    httpd, port = _serve_admin(data)
    token = httpd.admin.token
    try:
        status, payload = _raw_request(
            port,
            "POST",
            "/api/admin/gaia/apply",
            headers={"X-Rhizoma-Admin-Token": token},
            body='{"op": "cure"}',
        )
        # A loud 500 naming the refusal -- never a silent write elsewhere.
        assert status == 500
        assert payload["error"]
        assert "path" in payload["error"].lower()
        # Nothing was written anywhere: no caretaker state under the stated
        # dir, no default store under the monkeypatched HOME.
        assert not (tmp_path / "gaia-state").exists()
        assert not (tmp_path / "home" / ".local").exists()
    finally:
        httpd.shutdown()
        httpd.server_close()


# --- the observability batch, slice A: episode paging, live refresh, token budget ----
#
# Slice A of the studio dashboard observability batch: (1) ``/api/episodes``
# grows additive ``limit``/``offset``/``q``/``tag`` query params with a
# bounded default so the route never returns the whole store unbounded; the
# response stays the same JSON list (existing shape preserved); (2) an opt-in
# live-refresh checkbox (default OFF) re-fetches the active view on an
# interval and stamps a last-updated time -- stdlib JS only, no external
# assets; (3) the context view visualizes the token budget: a bar for
# ``tokens_used`` vs ``max_tokens``, per-item token share and the dropped
# items list. Every existing disclosure pin stays green.

def _many_rows(count):
    """Deterministic rows for the paging pins: even rows carry the ``deploy``
    tag and "deploy" content, odd rows carry "scaling" content and no tags."""
    rows = []
    for index in range(count):
        even = index % 2 == 0
        rows.append({
            "id": f"ep-{index:03d}",
            "title": f"Note {index}",
            "content": "the deploy bench" if even else "the scaling bench",
            "source": "wiki",
            "tags": ["deploy"] if even else [],
            "valid_from": None,
            "salience": 0.5,
            "valence": 0.0,
            "metadata": {},
            "created_at": f"2026-01-01T00:{index:02d}:00+00:00",
            "updated_at": "2026-01-01T00:00:00+00:00",
            "has_vector": False,
        })
    return rows


# -- feature 1: paging params, at the provider seam -----------------------------------

def test_episodes_honors_limit_offset_q_and_tag(tmp_path):
    rows = _many_rows(10)
    data = _data(tmp_path, rows=rows)
    # No params: the legacy unbounded list, order preserved (PRESERVE).
    assert [row["id"] for row in data.episodes()] == [
        row["id"] for row in rows
    ]
    assert [row["id"] for row in data.episodes(limit=3)] == [
        "ep-000", "ep-001", "ep-002"
    ]
    assert [row["id"] for row in data.episodes(offset=8)] == ["ep-008", "ep-009"]
    assert [row["id"] for row in data.episodes(limit=2, offset=1)] == [
        "ep-001", "ep-002"
    ]


def test_episodes_search_and_tag_filter(tmp_path):
    data = _data(tmp_path, rows=_many_rows(10))
    evens = [f"ep-{i:03d}" for i in range(0, 10, 2)]
    assert [row["id"] for row in data.episodes(q="deploy")] == evens
    # The search is case-insensitive.
    assert [row["id"] for row in data.episodes(q="DEPLOY")] == evens
    assert [row["id"] for row in data.episodes(q="scaling")] == [
        f"ep-{i:03d}" for i in range(1, 10, 2)
    ]
    assert [row["id"] for row in data.episodes(tag="deploy")] == evens
    assert data.episodes(tag="nope") == []
    # The filters compose: q over the tagged rows, then paged.
    combined = data.episodes(q="deploy", tag="deploy", limit=2, offset=1)
    assert [row["id"] for row in combined] == ["ep-002", "ep-004"]
    # A query that matches no tagged row: empty, never a crash.
    assert data.episodes(q="scaling", tag="deploy") == []
    # The list rows stay slim: no content, no metadata.
    assert "content" not in data.episodes(limit=1)[0]
    assert "metadata" not in data.episodes(limit=1)[0]


# -- feature 1: paging params in SQL, through the real store view ----------------------

def _seed_multi_store_db(path):
    """A four-row store in the documented shape for the SQL paging pins."""
    import sqlite3

    conn = sqlite3.connect(path)
    conn.execute(
        "CREATE TABLE observations ("
        " key TEXT PRIMARY KEY NOT NULL, id TEXT NOT NULL, title TEXT NOT NULL,"
        " content TEXT NOT NULL, source TEXT NOT NULL DEFAULT '',"
        " tags TEXT NOT NULL, valid_from TEXT, salience REAL NOT NULL DEFAULT 0.0,"
        " valence REAL NOT NULL DEFAULT 0.0, metadata TEXT NOT NULL DEFAULT '{}',"
        " vector BLOB, created_at TEXT NOT NULL, updated_at TEXT NOT NULL)"
    )
    conn.execute(f"PRAGMA user_version={studio.STORE_SCHEMA_VERSION}")
    for key, title, content, tags, created in (
        ("ep-1", "Deployment", "the product ships", '["deploy"]',
         "2026-01-01T00:00:00+00:00"),
        ("ep-2", "Scaling", "the scaling bench", "[]",
         "2026-02-01T00:00:00+00:00"),
        ("ep-3", "Literal", "a_c and more", '["other"]',
         "2026-03-01T00:00:00+00:00"),
        ("ep-4", "Wildcard", "abc", "[]",
         "2026-04-01T00:00:00+00:00"),
    ):
        conn.execute(
            "INSERT INTO observations (key, id, title, content, source, tags,"
            " valid_from, salience, valence, metadata, vector, created_at,"
            " updated_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (key, key, title, content, "wiki", tags, None, 0.5, 0.0, "{}",
             None, created, created),
        )
    conn.commit()
    conn.close()


def test_sqlite_store_view_rows_paging_is_sql_level(tmp_path):
    db = tmp_path / "store.sqlite3"
    _seed_multi_store_db(db)
    view = studio.SqliteStoreView(db)
    # No params: every row, chronological (the legacy shape, PRESERVE).
    assert [row["id"] for row in view.rows()] == ["ep-1", "ep-2", "ep-3", "ep-4"]
    assert [row["id"] for row in view.rows(limit=2)] == ["ep-1", "ep-2"]
    assert [row["id"] for row in view.rows(limit=2, offset=1)] == [
        "ep-2", "ep-3"
    ]
    assert view.rows(limit=10, offset=10) == []


def test_sqlite_store_view_rows_search_and_tag_filters_are_sql_level(tmp_path):
    db = tmp_path / "store.sqlite3"
    _seed_multi_store_db(db)
    view = studio.SqliteStoreView(db)
    # The search matches title or content, case-insensitively.
    assert [row["id"] for row in view.rows(q="product")] == ["ep-1"]
    assert [row["id"] for row in view.rows(q="SCALING")] == ["ep-2"]
    assert view.rows(q="no-such-term") == []
    # LIKE wildcards stay literal: an underscore must not match any character
    # (unescaped, "a_c" would also match the "abc" row).
    assert [row["id"] for row in view.rows(q="a_c")] == ["ep-3"]
    # The tag filter matches exact tags (json_each over the stored array).
    assert [row["id"] for row in view.rows(tag="deploy")] == ["ep-1"]
    assert [row["id"] for row in view.rows(tag="other")] == ["ep-3"]
    assert view.rows(tag="dep") == []  # exact tag, never a prefix
    # The filters compose with paging.
    assert [row["id"] for row in view.rows(q="e", tag="deploy", limit=1)] == ["ep-1"]


# -- feature 1: paging params over HTTP, bounded default --------------------------------

def test_episodes_route_is_bounded_by_default_and_honors_params(tmp_path):
    data = _data(tmp_path, rows=_many_rows(60))
    httpd, port = _serve(data)
    try:
        # The bounded default: the route never returns the whole store.
        status, _, body = _get(port, "/api/episodes")
        assert status == 200
        episodes = json.loads(body)
        assert isinstance(episodes, list)  # the response shape is unchanged
        assert len(episodes) == 50
        assert [row["id"] for row in episodes][:2] == ["ep-000", "ep-001"]
        # An explicit limit pages.
        status, _, body = _get(port, "/api/episodes?limit=10&offset=50")
        episodes = json.loads(body)
        assert [row["id"] for row in episodes] == [
            f"ep-{i:03d}" for i in range(50, 60)
        ]
        # The search and the tag filter reach the route.
        status, _, body = _get(port, "/api/episodes?q=scaling&limit=5")
        episodes = json.loads(body)
        assert [row["id"] for row in episodes] == [
            f"ep-{i:03d}" for i in range(1, 10, 2)
        ][:5]
        status, _, body = _get(port, "/api/episodes?tag=deploy&limit=3")
        episodes = json.loads(body)
        assert [row["id"] for row in episodes] == ["ep-000", "ep-002", "ep-004"]
        status, _, body = _get(port, "/api/episodes?q=nope")
        assert json.loads(body) == []
    finally:
        httpd.shutdown()
        httpd.server_close()


def test_episodes_route_refuses_bad_paging_params_with_400(tmp_path):
    httpd, port = _serve(_data(tmp_path, rows=_many_rows(5)))
    try:
        for query in (
            "limit=0", "limit=501", "limit=abc", "offset=-1", "offset=abc",
            "offset=1000001", "q=" + "x" * 257, "tag=" + "y" * 257,
        ):
            try:
                _get(port, "/api/episodes?" + query)
                assert False, f"expected a 400 for {query!r}"
            except urllib.error.HTTPError as exc:
                assert exc.code == 400, query
                assert json.loads(exc.read())["error"]
        # The store is untouched by every refusal: the read-only contract holds.
        status, _, body = _get(port, "/api/episodes")
        assert len(json.loads(body)) == 5
    finally:
        httpd.shutdown()
        httpd.server_close()


# -- feature 2: the live-refresh toggle (HTML pins, default OFF) -------------------------

def test_index_html_live_refresh_toggle_is_opt_in_and_stamped():
    html = studio.INDEX_HTML
    # The toggle exists, is a checkbox, and is OFF by default: the exact
    # markup carries no ``checked`` attribute.
    assert '<input type="checkbox" id="live-refresh">' in html
    assert 'id="live-refresh" checked' not in html
    # The interval re-fetch is stdlib JS only: no external asset, no library.
    assert "setInterval" in html
    assert "live-refresh" in html
    # The last-updated stamp exists.
    assert 'id="last-updated"' in html
    assert "last updated" in html
    # The self-contained page rule still holds: no network asset crept in.
    assert "http://" not in html.replace("http://www.w3.org", "")


# -- feature 3: the token-budget visualization ------------------------------------------

def test_context_items_carry_their_token_share(tmp_path):
    data = _data(tmp_path)
    bundle = data.context("deployment wheel", max_tokens=200)
    assert bundle["items"]
    for item in bundle["items"]:
        assert isinstance(item["tokens"], int)
        assert item["tokens"] > 0
    # The per-item shares sum to the bundle's own token count: the same math
    # build_context ran, not a second estimate.
    assert sum(item["tokens"] for item in bundle["items"]) == bundle["tokens_used"]
    # The dropped list stays available for the visualization.
    assert isinstance(bundle["dropped"], list)


def test_context_route_serves_item_tokens_over_http(tmp_path):
    httpd, port = _serve(_data(tmp_path))
    try:
        status, _, body = _get(port, "/api/context?query=deployment&max_tokens=100")
        assert status == 200
        bundle = json.loads(body)
        assert bundle["items"]
        assert all(item["tokens"] > 0 for item in bundle["items"])
        assert sum(item["tokens"] for item in bundle["items"]) == bundle["tokens_used"]
    finally:
        httpd.shutdown()
        httpd.server_close()


def test_index_html_renders_the_token_bar_and_the_dropped_list():
    html = studio.INDEX_HTML
    # The budget bar: a fill element sized against the budget.
    assert "token-bar" in html
    assert "bar-fill" in html
    assert "tokens_used" in html and "max_tokens" in html
    # The per-item share and the dropped-items list are rendered.
    assert "per-item token share" in html
    assert "dropped" in html
    assert "bundle.dropped" in html


# --- the observability batch, slice B: retrieval trace panel + export button ----------
#
# Slice B of the studio dashboard observability batch: (1) the retrieval
# explanation grows a trace panel -- every returned item carries a score bar
# value, its component evidence (the keyword terms with their per-term
# scores) and per-stage latency in milliseconds, measured with
# ``time.perf_counter`` around the existing stages without touching the
# retrieval semantics or the scores; the store's vector state is disclosed
# honestly; the keyword-only disclosure pin stays green. (2) A read-only
# ``GET /api/export/view`` serves the ``rhizoma-view/1`` JSON built from the
# stored rows through the exporter's own validation, plus a download button
# in the page (stdlib JS, no external assets); every non-GET stays refused.

_TRACE_ROWS = [
    {
        "id": "ep-a",
        "title": "Wheel",
        "content": "a note about circles",
        "source": "wiki",
        "tags": [],
        "valid_from": None,
        "salience": 0.5,
        "valence": 0.0,
        "metadata": {},
        "created_at": "2026-01-01T00:00:00+00:00",
        "updated_at": "2026-01-01T00:00:00+00:00",
        "has_vector": False,
    },
    {
        "id": "ep-b",
        "title": "Wheel again",
        "content": "the wheel bench spins",
        "source": "wiki",
        "tags": [],
        "valid_from": None,
        "salience": 0.5,
        "valence": 0.0,
        "metadata": {},
        "created_at": "2026-02-01T00:00:00+00:00",
        "updated_at": "2026-02-01T00:00:00+00:00",
        "has_vector": True,
    },
]


# -- feature 1: the retrieval trace panel ----------------------------------------------

def test_retrieval_explain_items_carry_score_bar_evidence_and_timing(tmp_path):
    data = _data(tmp_path, rows=_TRACE_ROWS)
    report = data.retrieval_explain("wheel")
    # The keyword-only disclosure pin stays green (PRESERVE).
    assert report["path"] == "keyword-only"
    assert "keyword" in report["disclosure"]
    assert "smart_search" in report["disclosure"]
    assert "semantic" in report["disclosure"]
    items = {item["id"]: item for item in report["items"]}
    assert set(items) == {"ep-a", "ep-b"}
    # The scores are unchanged: the shipped keyword math, byte-identical.
    assert items["ep-a"]["score"] == 1.0  # title hit only
    assert items["ep-b"]["score"] == 2.0  # title hit + content hit
    # The score bar: the score against the top returned score.
    assert items["ep-a"]["score_bar"] == 0.5
    assert items["ep-b"]["score_bar"] == 1.0
    # The component evidence: the keyword terms with their per-term scores.
    assert items["ep-a"]["evidence"] == [
        {"term": "wheel", "score": 1, "in_title": True, "in_content": False}
    ]
    assert items["ep-b"]["evidence"] == [
        {"term": "wheel", "score": 2, "in_title": True, "in_content": True}
    ]
    # Per-item latency and the per-stage latency, in milliseconds.
    for item in report["items"]:
        assert item["timing_ms"]["scoring"] >= 0.0
    stages = report["timing_ms"]
    assert set(stages) == {"candidates", "scoring", "ranking"}
    for value in stages.values():
        assert value >= 0.0
    # The honest vector disclosure: ep-b carries a vector.
    assert report["has_vectors"] is True
    assert "vector" in report["vector_disclosure"].lower()
    # The explanation stays slim evidence: no content copies.
    for item in report["items"]:
        assert "content" not in item


def test_retrieval_explain_discloses_the_vector_state_honestly(tmp_path):
    # A store whose rows carry no vector: the disclosure says so plainly.
    no_vectors = [dict(row, has_vector=False) for row in _TRACE_ROWS]
    report = _data(tmp_path, rows=no_vectors).retrieval_explain("wheel")
    assert report["has_vectors"] is False
    assert "no stored row carries" in report["vector_disclosure"].lower()
    # The keyword-only disclosure pin stays green in both states (PRESERVE).
    assert report["path"] == "keyword-only"
    assert "smart_search" in report["disclosure"]


def test_retrieval_explain_route_serves_the_trace_panel_over_http(tmp_path):
    httpd, port = _serve(_data(tmp_path, rows=_TRACE_ROWS))
    try:
        status, _, body = _get(port, "/api/retrieval-explain?query=wheel")
        assert status == 200
        report = json.loads(body)
        assert report["path"] == "keyword-only"
        assert set(report["timing_ms"]) == {"candidates", "scoring", "ranking"}
        assert "has_vectors" in report
        assert "vector_disclosure" in report
        for item in report["items"]:
            assert 0.0 <= item["score_bar"] <= 1.0
            assert item["evidence"]
            assert "scoring" in item["timing_ms"]
    finally:
        httpd.shutdown()
        httpd.server_close()


def test_index_html_retrieval_panel_renders_scores_latency_and_vectors():
    html = studio.INDEX_HTML
    # The score bar, the per-stage latency and the vector disclosure render.
    assert "score-bar" in html
    assert "score_bar" in html
    assert "timing_ms" in html
    assert "has_vectors" in html
    assert "vector_disclosure" in html
    # The self-contained page rule still holds: no network asset crept in.
    assert "http://" not in html.replace("http://www.w3.org", "")


# -- feature 2: the export button ------------------------------------------------------

def test_export_store_rows_seam_is_additive_and_validates():
    # The additive seam maps store rows through the exporter's own validation
    # (rows without valid_from need the documented now= hint, like any export).
    document = memory_view_export.export_store_rows(
        _TRACE_ROWS, now="2026-01-01T00:00:00+00:00"
    )
    assert document["schema"] == "rhizoma-view/1"
    assert [node["id"] for node in document["nodes"]] == ["ep-a", "ep-b"]
    node = document["nodes"][0]
    assert node["source_path"] == "wiki"  # source lands on source_path
    assert "source" not in node
    assert "metadata" not in node
    # Existing export behavior is untouched (PRESERVE): export_graph still
    # maps Observation-like records the same way, same schema id.
    from memory_stack import Observation

    direct = memory_view_export.export_graph(
        [Observation(id="x", title="t", content="c",
                     valid_from="2026-01-01T00:00:00+00:00")]
    )
    assert direct["schema"] == "rhizoma-view/1"
    # A row without an id is a loud validation error, never a silent drop.
    with pytest.raises(ValueError):
        memory_view_export.export_store_rows([{"title": "t", "content": "c"}])


def test_export_view_provider_builds_a_valid_rhizoma_view_document(tmp_path):
    data = _data(tmp_path)
    document = data.export_view()
    assert document["schema"] == "rhizoma-view/1"
    assert [node["id"] for node in document["nodes"]] == ["ep-1", "ep-2"]
    # The exporter's own validation: re-exporting the document passes.
    revalidated = memory_view_export.export_graph(document["nodes"], document["edges"])
    assert revalidated["schema"] == "rhizoma-view/1"
    node = next(n for n in document["nodes"] if n["id"] == "ep-1")
    assert node["source_path"] == "wiki"
    assert node["valid_from"] == "2026-01-01T00:00:00+00:00"
    assert node["tags"] == ["deploy"]
    assert node["salience"] == 0.8
    # ep-2 stores no valid_from: the now= fallback fills it, never an
    # invented instant without one.
    node2 = next(n for n in document["nodes"] if n["id"] == "ep-2")
    assert node2["valid_from"]


def test_export_route_serves_valid_rhizoma_view_json_over_http(tmp_path):
    httpd, port = _serve(_data(tmp_path))
    try:
        status, content_type, body = _get(port, "/api/export/view")
        assert status == 200
        assert "json" in content_type
        document = json.loads(body)
        assert document["schema"] == "rhizoma-view/1"
        # The exporter's own validation accepts the served document.
        memory_view_export.export_graph(document["nodes"], document["edges"])
    finally:
        httpd.shutdown()
        httpd.server_close()


def test_export_route_refuses_non_get_methods_with_405(tmp_path):
    httpd, port = _serve(_data(tmp_path))
    try:
        for method in ("POST", "PUT", "DELETE", "PATCH"):
            status, _body = _request_method(port, "/api/export/view", method)
            assert status == 405, method
        # The read-only contract holds: the route still serves its GET.
        status, _, body = _get(port, "/api/export/view")
        assert status == 200
        assert json.loads(body)["schema"] == "rhizoma-view/1"
    finally:
        httpd.shutdown()
        httpd.server_close()


def test_index_html_has_the_export_download_button():
    html = studio.INDEX_HTML
    # The download button exists and names the read-only export route.
    assert 'id="export-view"' in html
    assert "/api/export/view" in html
    assert "download" in html
    assert "rhizoma-view-1.json" in html
    # Stdlib JS only: no external asset crept in.
    assert "http://" not in html.replace("http://www.w3.org", "")


# --- the observability review hardening: advisory findings R2-001/R2-002 and the
# --- R3 studio pins (lineage review-9f70b0b6261218e0)
#
# Eight non-blocking advisory findings from the native review of the Studio
# observability slice A, closed as hardening on the read-only surface: the
# public context-builder seam (R2-001), the uniform bounded guards (R2-002),
# the tag filter proven against the real store schema, the fake/SQL parity
# pin, the LIKE wildcard escape pins, the live-refresh race/teardown fix, and
# the token-share sum pinned on structurally different bundles.

# -- R2-001: the studio binds the public context-builder seam -------------------------


def test_studio_binds_the_public_context_builder_seam():
    # The additive public seam ``item_token_share`` exists and is exported,
    # the studio module imports no underscore name from context_builder, and
    # the token share goes through the public function -- so a future
    # internal refactor of context_builder cannot take the studio module down
    # via ImportError.
    import ast
    import inspect

    from rhizoma.context import context_builder

    assert "item_token_share" in context_builder.__all__
    item = {"id": "x", "title": "T", "content": "hello world"}
    assert context_builder.item_token_share(item) == (
        context_builder.estimate_tokens(
            context_builder._render_section(item, True)
        )
    )
    source = inspect.getsource(studio)
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module == (
            "rhizoma.context.context_builder"
        ):
            for alias in node.names:
                assert not alias.name.startswith("_"), alias.name
    # The context view's per-item share is the public seam itself.
    assert studio.item_token_share is context_builder.item_token_share
    assert "item_token_share(item)" in source


# -- R2-002: the route's guards are uniform, with the exact messages ------------------


def test_episodes_route_guards_are_uniform_and_their_messages_exact(tmp_path):
    # The offset and the filter-length bounds run through the shared
    # bounded-int / bounded-text helpers, so every 400 carries the one
    # uniform shape -- pinned exactly here (the fold must not change any
    # message or bound).
    httpd, port = _serve(_data(tmp_path, rows=_many_rows(5)))
    try:
        expected = {
            "offset=-1": "offset must be within 0..1000000, got -1",
            "offset=abc": "offset must be an integer, got 'abc'",
            "offset=1000001": "offset must be within 0..1000000, got 1000001",
            "limit=0": "limit must be within 1..500, got 0",
            "limit=501": "limit must be within 1..500, got 501",
            "q=" + "x" * 257: "q is limited to 256 characters",
            "tag=" + "y" * 257: "tag is limited to 256 characters",
        }
        for query, message in expected.items():
            try:
                _get(port, "/api/episodes?" + query)
                assert False, f"expected a 400 for {query!r}"
            except urllib.error.HTTPError as exc:
                assert exc.code == 400, query
                assert json.loads(exc.read())["error"] == message, query
        # The valid bounds still serve: offset=0 and a bounded limit.
        status, _, body = _get(port, "/api/episodes?offset=0&limit=2")
        assert status == 200
        assert [row["id"] for row in json.loads(body)] == ["ep-000", "ep-001"]
        # A maximum-length filter is accepted at the bound.
        status, _, body = _get(port, "/api/episodes?q=" + "z" * 256)
        assert status == 200
        assert json.loads(body) == []
    finally:
        httpd.shutdown()
        httpd.server_close()


# -- R3: the tag filter, the fake/SQL parity, and the LIKE wildcard escapes ------------

def _parity_rows():
    """The shared fixture for the parity pin and the wildcard pins: mixed
    case, tags, a literal ``%``, a literal backslash and a literal
    underscore, in chronological id order."""
    return [
        ("p-1", "Deploy Notes", "the deploy bench runs", '["deploy"]'),
        ("p-2", "Scaling", "the scaling bench", "[]"),
        ("p-3", "Mixed CASE", "DEPLOY mixed case", '["Deploy"]'),
        ("p-4", "Plain", "nothing special", '["other"]'),
        ("p-5", "Percent", "100% pure cotton", "[]"),
        ("p-6", "Pct two", "100abc pure", "[]"),
        ("p-7", "Slash path", "back\\slash path", "[]"),
        ("p-8", "Plain slash", "backslash path", "[]"),
        ("p-9", "Under", "a_c and more", "[]"),
        ("p-10", "Under two", "abc and more", "[]"),
    ]


def _seed_parity_store_db(path):
    """Seed the documented store shape with the parity fixture, directly."""
    import sqlite3

    conn = sqlite3.connect(path)
    conn.execute(
        "CREATE TABLE observations ("
        " key TEXT PRIMARY KEY NOT NULL, id TEXT NOT NULL, title TEXT NOT NULL,"
        " content TEXT NOT NULL, source TEXT NOT NULL DEFAULT '',"
        " tags TEXT NOT NULL, valid_from TEXT, salience REAL NOT NULL DEFAULT 0.0,"
        " valence REAL NOT NULL DEFAULT 0.0, metadata TEXT NOT NULL DEFAULT '{}',"
        " vector BLOB, created_at TEXT NOT NULL, updated_at TEXT NOT NULL)"
    )
    conn.execute(f"PRAGMA user_version={studio.STORE_SCHEMA_VERSION}")
    for index, (key, title, content, tags) in enumerate(_parity_rows()):
        created = f"2026-01-{index + 1:02d}T00:00:00+00:00"
        conn.execute(
            "INSERT INTO observations (key, id, title, content, source, tags,"
            " valid_from, salience, valence, metadata, vector, created_at,"
            " updated_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (key, key, title, content, "wiki", tags, None, 0.5, 0.0, "{}",
             None, created, created),
        )
    conn.commit()
    conn.close()


def _fake_parity_rows():
    """The same fixture as the fake store's row dicts: the ids, titles,
    contents and tags the SQL side stores."""
    return [
        {
            "id": key,
            "title": title,
            "content": content,
            "source": "wiki",
            "tags": json.loads(tags),
            "valid_from": None,
            "salience": 0.5,
            "valence": 0.0,
            "metadata": {},
            "created_at": f"2026-01-{index + 1:02d}T00:00:00+00:00",
            "updated_at": "2026-01-01T00:00:00+00:00",
            "has_vector": False,
        }
        for index, (key, title, content, tags) in enumerate(_parity_rows())
    ]


def test_fake_store_and_sql_view_agree_on_the_same_queries(tmp_path):
    # The fake's ``rows`` is a test seam for the provider's shape -- it
    # lowercases in Python while the SQL view uses SQLite's ASCII LIKE
    # folding -- so this pin runs the same q/tag/limit/offset queries through
    # BOTH seams over the same seeded fixture and asserts identical result
    # ids and order. Any divergence between the fake and the production SQL
    # semantics fails here.
    db = tmp_path / "parity.sqlite3"
    _seed_parity_store_db(db)
    fake = _data(tmp_path, rows=_fake_parity_rows())
    real = studio.StudioData(
        store=studio.SqliteStoreView(db),
        store_path=db,
        graph_path=tmp_path / "absent-graph.sqlite3",
        invalidations_path=tmp_path / "absent-invalidations.json",
        provenance_path=tmp_path / "absent-provenance.json",
        backups_dir=tmp_path / "absent-backups",
    )
    queries = (
        {},
        {"limit": 3},
        {"limit": 2, "offset": 2},
        {"limit": 10, "offset": 10},
        {"q": "deploy"},
        {"q": "DEPLOY"},
        {"q": "bench"},
        {"q": "no-such-term"},
        {"q": "100%"},
        {"q": "100abc"},
        {"q": "%"},
        {"q": "back\\slash"},
        {"q": "backslash"},
        {"q": "a_c"},
        {"q": "abc"},
        {"tag": "deploy"},
        {"tag": "Deploy"},
        {"tag": "other"},
        {"tag": "nope"},
        {"q": "deploy", "tag": "deploy", "limit": 2, "offset": 1},
        {"q": "bench", "tag": "deploy", "limit": 1},
    )
    for kwargs in queries:
        fake_ids = [row["id"] for row in fake.episodes(**kwargs)]
        real_ids = [row["id"] for row in real.episodes(**kwargs)]
        assert fake_ids == real_ids, kwargs


def test_like_pattern_escapes_percent_and_backslash_literals(tmp_path):
    # ``_like_pattern`` escapes ``\\``, ``%`` and ``_``; the underscore case
    # was already pinned, so this seeds the literal ``%`` and backslash rows
    # and proves the escapes hold in the real SQL view (the fake agrees via
    # the parity pin above).
    db = tmp_path / "parity.sqlite3"
    _seed_parity_store_db(db)
    view = studio.SqliteStoreView(db)
    # A literal ``%`` matches only the row that carries it: unescaped, the
    # pattern "%100%%" would also match the "100abc" row.
    assert [row["id"] for row in view.rows(q="100%")] == ["p-5"]
    assert [row["id"] for row in view.rows(q="%")] == ["p-5"]
    # A literal backslash matches only the row that carries it.
    assert [row["id"] for row in view.rows(q="back\\slash")] == ["p-7"]
    assert [row["id"] for row in view.rows(q="backslash")] == ["p-8"]
    # The underscore escape stays pinned alongside (PRESERVE): "a_c" matches
    # only the literal-underscore row, and "abc" the plain rows (p-6 carries
    # "100abc", p-10 "abc and more").
    assert [row["id"] for row in view.rows(q="a_c")] == ["p-9"]
    assert [row["id"] for row in view.rows(q="abc")] == ["p-6", "p-10"]


def test_tag_filter_runs_against_the_real_store_schema(tmp_path):
    # The tag filter's ``EXISTS (SELECT 1 FROM json_each(tags) ...)`` runs
    # against a database produced by the real store class (LocalStore), not
    # only a hand-seeded table or the fake: the production schema stores tags
    # as a JSON array and JSON1 works there.
    import sqlite3

    from local_store import LocalStore
    from memory_stack import Observation

    store = LocalStore(tmp_path / "store.sqlite3")
    store.write(
        [
            Observation(
                id="ep-tag",
                title="Tagged",
                content="carries the deploy tag",
                source="wiki",
                tags=("deploy",),
                valid_from="2026-01-01T00:00:00+00:00",
            ),
            Observation(
                id="ep-plain",
                title="Plain",
                content="carries no tags",
                source="wiki",
                tags=(),
                valid_from="2026-01-01T00:00:00+00:00",
            ),
        ]
    )
    data = studio.StudioData(
        store=studio.SqliteStoreView(store.path),
        store_path=store.path,
        graph_path=tmp_path / "absent-graph.sqlite3",
        invalidations_path=tmp_path / "absent-invalidations.json",
        provenance_path=tmp_path / "absent-provenance.json",
        backups_dir=tmp_path / "absent-backups",
    )
    httpd, port = _serve(data)
    try:
        status, _, body = _get(port, "/api/episodes?tag=deploy")
        assert status == 200
        assert [row["id"] for row in json.loads(body)] == ["ep-tag"]
        status, _, body = _get(port, "/api/episodes?tag=nope")
        assert status == 200
        assert json.loads(body) == []
        # The production schema really stores the tags as a JSON array.
        conn = sqlite3.connect(f"file:{store.path}?mode=ro", uri=True)
        stored = conn.execute(
            "SELECT tags FROM observations WHERE id = 'ep-tag'"
        ).fetchone()[0]
        conn.close()
        assert json.loads(stored) == ["deploy"]
    finally:
        httpd.shutdown()
        httpd.server_close()


# -- R3: the live-refresh race and teardown (inline JS pins, default OFF) --------------


def test_index_html_serializes_renders_and_stops_the_refresh_timer():
    # The inline JS serializes renders with a monotonically increasing
    # request id (a stale response is discarded, so a slow render can never
    # land after a newer one) and stops the interval on view navigation
    # change and on pagehide/visibility teardown. The toggle stays default
    # OFF.
    html = studio.INDEX_HTML
    # Render serialization: a request id per render, stale responses dropped.
    assert "renderSeq" in html
    assert "seq !== renderSeq" in html
    # The timer stops when the page goes away or the tab is hidden.
    assert 'window.addEventListener("pagehide", stopRefresh)' in html
    assert '"visibilitychange"' in html
    assert "document.hidden" in html
    # The shared stop path clears the interval and syncs the checkbox.
    assert "function stopRefresh" in html
    assert "clearInterval(refreshTimer)" in html
    # A view navigation change stops the timer before the new view renders.
    nav_handler = html.split('nav.addEventListener("click"')[1]
    assert "stopRefresh()" in nav_handler[: nav_handler.index("});")]
    # Default OFF stays: the markup carries no ``checked`` attribute.
    assert 'id="live-refresh" checked' not in html
    # The self-contained page rule still holds: no network asset crept in.
    assert "http://" not in html.replace("http://www.w3.org", "")


# -- R3: the token-share sum pinned on structurally different bundles ------------------

_SHARE_ROWS = [
    {
        "id": "dup-a",
        "title": "Alpha",
        "content": "identical duplicated content",
        "source": "wiki",
        "tags": [],
        "valid_from": None,
        "salience": 0.5,
        "valence": 0.0,
        "metadata": {},
        "created_at": "2026-01-01T00:00:00+00:00",
        "updated_at": "2026-01-01T00:00:00+00:00",
        "has_vector": False,
    },
    {
        "id": "dup-b",
        "title": "Beta",
        "content": "identical duplicated content",
        "source": "wiki",
        "tags": [],
        "valid_from": None,
        "salience": 0.5,
        "valence": 0.0,
        "metadata": {},
        "created_at": "2026-01-02T00:00:00+00:00",
        "updated_at": "2026-01-02T00:00:00+00:00",
        "has_vector": False,
    },
    {
        "id": "solo",
        "title": "Solo",
        "content": "unique content here",
        "source": "wiki",
        "tags": [],
        "valid_from": None,
        "salience": 0.5,
        "valence": 0.0,
        "metadata": {},
        "created_at": "2026-01-03T00:00:00+00:00",
        "updated_at": "2026-01-03T00:00:00+00:00",
        "has_vector": False,
    },
]


def test_context_token_shares_sum_on_dropped_and_single_item_bundles(tmp_path):
    # The shares-sum-to-tokens_used identity is pinned on structurally
    # different bundles too: one with dropped items (a dedup duplicate) and
    # one that packs a single item.
    from rhizoma.context.context_builder import item_token_share

    data = _data(tmp_path, rows=_SHARE_ROWS)
    # A generous budget: the duplicate content is dropped, and the shares of
    # the included items still sum to tokens_used exactly.
    bundle = data.context("identical duplicated unique", max_tokens=1000)
    assert bundle["dropped"], "the fixture must exercise a dropped item"
    assert bundle["items"]
    assert sum(item["tokens"] for item in bundle["items"]) == bundle["tokens_used"]
    # A single-item bundle: a budget that fits exactly one section.
    solo_cost = item_token_share(
        {"id": "solo", "title": "Solo", "content": "unique content here"}
    )
    single = data.context("identical duplicated unique", max_tokens=solo_cost)
    assert [item["id"] for item in single["items"]] == ["solo"]
    assert single["dropped"]
    assert single["tokens_used"] == solo_cost
    assert sum(item["tokens"] for item in single["items"]) == single["tokens_used"]


# --- explorer proposal item 8: deep-linking + structured memory detail ----------------
#
# Item 8 of the explorer proposal, all additive UI over the existing
# read-only routes (no route or JSON shape changes): (1) hash routing /
# deep-linking -- nav buttons and episode rows set ``location.hash``
# (``#/episodes``, ``#/episodes/3``, ``#/timeline``, ``#/gaia``), and on
# load and on ``hashchange`` the app opens the matching view, with
# ``#/episodes/<id>`` opening that episode's detail directly; users who
# never use hashes keep the existing behavior (an empty or unknown hash
# falls back to the default view). (2) The episode detail grows a
# structured panel -- title, kind/scope, tags, created/updated,
# salience/valence, confidence/trust when present -- with the raw JSON
# kept behind a "raw" toggle so nothing is lost. (3) The detail panel
# cross-links to the provenance ledger filtered by that id and to the
# retrieval view pre-filled with a query built from the episode's
# title/tags ("why retrieved"), so a memory traces to provenance and to
# retrieval evidence.

def test_index_html_nav_and_rows_deep_link_via_location_hash():
    html = studio.INDEX_HTML
    # Nav buttons route through location.hash ("#/graph", "#/episodes", ...).
    assert 'const target = "#/" + button.dataset.view;' in html
    assert "location.hash = target;" in html
    # Episode rows deep-link to the episode's own hash.
    assert '"#/episodes/" + encodeURIComponent(row.dataset.id)' in html
    # hashchange (and the initial load) route through the one hash parser.
    assert 'window.addEventListener("hashchange", routeFromHash)' in html
    assert "routeFromHash()" in html
    # The parser falls back to the default view for an empty or unknown
    # hash: users who never use hashes keep the existing behavior.
    assert 'route.view || "graph"' in html
    # The self-contained page rule still holds: no network asset crept in.
    assert "http://" not in html.replace("http://www.w3.org", "")


def test_index_html_hashchange_opens_the_view_and_the_episode_detail():
    html = studio.INDEX_HTML
    # The one hash parser: view name plus the optional focus part.
    assert "function hashRoute()" in html
    assert "function routeFromHash()" in html
    assert "bindView(route.view" in html
    # #/episodes/<id> opens that episode's detail directly: the focus id
    # reaches the detail fetch through the episodes view wiring.
    assert 'if (focus && name === "episodes") showDetail(focus);' in html
    # The detail still fetches through the existing read-only route.
    assert 'api("/api/episodes/" + encodeURIComponent(id))' in html
    # The cross-view focus reaches the provenance and retrieval views too
    # (the detail panel's links navigate by hash).
    assert "function wireView(name, focus)" in html
    # The self-contained page rule still holds: no network asset crept in.
    assert "http://" not in html.replace("http://www.w3.org", "")


def test_index_html_detail_panel_is_structured_with_a_raw_toggle():
    html = studio.INDEX_HTML
    # The structured panel renders the key fields of the episode payload.
    assert "function detailPanel(memory)" in html
    for field in (
        "created_at",
        "updated_at",
        "valid_from",
        "salience",
        "valence",
        "scope.",
        "tags",
        "has_vector",
    ):
        assert field in html, field
    # confidence/trust render only when present.
    assert '"confidence"' in html
    assert '"trust"' in html
    # The raw JSON stays available behind the "raw" toggle: nothing lost.
    assert 'id="detail-raw-toggle"' in html
    assert 'id="detail-raw"' in html
    assert "JSON.stringify(memory, null, 2)" in html
    # The toggle flips the raw block's visibility.
    assert "detail-raw-toggle" in html and "detail-raw" in html
    # The self-contained page rule still holds: no network asset crept in.
    assert "http://" not in html.replace("http://www.w3.org", "")


def test_index_html_detail_cross_links_to_provenance_and_retrieval():
    html = studio.INDEX_HTML
    # The provenance cross-link filters the ledger by the episode's id.
    assert '"#/provenance/" + encodeURIComponent(memory.id)' in html
    assert "provenance ledger" in html
    # The retrieval cross-link pre-fills "why retrieved" with a query built
    # from the episode's title and tags.
    assert '"#/why-retrieved/" + encodeURIComponent(query)' in html
    assert "why retrieved" in html
    # The query is built from the title and the tags.
    assert "[memory.title].concat(memory.tags" in html
    # The provenance and retrieval views consume the focus part: the
    # pre-filled input and the auto-run of the existing lookup/explain.
    assert 'main.querySelector("#prov-id").value = focus' in html
    assert 'main.querySelector("#why-query").value = focus' in html
    # The self-contained page rule still holds: no network asset crept in.
    assert "http://" not in html.replace("http://www.w3.org", "")


def test_episode_payload_carries_the_detail_panel_fields(tmp_path):
    # Provider-level pin: the payload the structured panel renders over
    # carries every field it names (the panel is additive UI over the
    # existing /api/episodes/<id> shape).
    data = _data(tmp_path)
    memory = data.episode("ep-1")
    for field in (
        "id",
        "title",
        "source",
        "tags",
        "salience",
        "valence",
        "created_at",
        "updated_at",
        "metadata",
        "has_vector",
    ):
        assert field in memory, field


def test_index_html_inline_script_is_parseable_javascript():
    # The inline script must be valid JavaScript: the served page carries
    # the whole app, so one unescaped quote inside a JS string literal kills
    # every view (the hash router included). The three historical spots --
    # the agent-network and gaia unavailable notices (double quotes inside a
    # double-quoted JS string) and the gaia review note (an apostrophe
    # inside a single-quoted JS string) -- are pinned in their fixed form,
    # and when node is available the served script is syntax-checked whole.
    import shutil
    import subprocess

    html = studio.INDEX_HTML
    assert '<h2>agent network</h2><p class="muted">' in html
    assert '<h2>gaia</h2><p class="muted">unavailable: ' in html
    # The delivered JS escapes the apostrophe ("caretaker\'s"), never a bare
    # one inside the single-quoted string.
    assert "caretaker\\'s resumable cursor" in html
    node = shutil.which("node")
    if node is None:
        pytest.skip("node is not available for the JS syntax check")
    script = html.split("<script>", 1)[1].rsplit("</script>", 1)[0]
    import tempfile

    with tempfile.NamedTemporaryFile(
        "w", suffix=".js", delete=False
    ) as handle:
        handle.write(script)
        path = handle.name
    result = subprocess.run(
        [node, "--check", path], capture_output=True, text=True, check=False
    )
    assert result.returncode == 0, result.stderr


# --- explorer proposal item 6: Gaia action timeline + admin UX -------------------------
#
# Item 6 of the explorer proposal, all additive over the existing read-only
# routes and the opt-in admin mode (no route or JSON shape changes, the
# additive plan-preview GET excepted): (1) the Gaia decisions/trace data
# renders on a timestamp axis -- inline SVG marks positioned by each
# decision's timestamp, stdlib JS only, no external assets, with the honest
# ``unavailable`` behavior kept when Gaia state is absent; (2) every
# quarantine row grows a "restore" button performing the existing opt-in
# admin restore (POST /api/admin/gaia/restore with the token header) after a
# confirmation step -- the token handling stays exactly as shipped and the
# token never leaks into HTML/JS source; (3) the admin apply action grows a
# two-step flow -- a read-only GET plan preview first, then a confirm button
# performs the POST apply behind the same opt-in admin token.

# -- feature 1: the Gaia action timeline ------------------------------------------------


def test_index_html_gaia_action_timeline_renders_decision_marks():
    html = studio.INDEX_HTML
    # The timeline renders from the decisions payload: a function placing
    # each entry on a timestamp axis as an inline SVG mark.
    assert "function gaiaTimeline(entries)" in html
    assert "Date.parse" in html
    # Each mark carries its id, action kind and outcome (hover label).
    assert '"id: "' in html
    assert '" | op: "' in html
    assert '" | outcome: "' in html
    # Inline SVG, stdlib JS only: no external asset crept in (the w3.org
    # SVG namespace is the one allowed exception, as everywhere else).
    assert "<svg" in html
    assert 'xmlns="http://www.w3.org/2000/svg"' in html
    assert "http://" not in html.replace("http://www.w3.org", "")
    # The gaia view renders the timeline from the decisions payload, and
    # only when the decisions readout is available: the honest unavailable
    # behavior stays (the decisions-unavailable branch is unchanged).
    assert "gaiaTimeline(decisions.entries)" in html
    assert "action timeline" in html
    assert "unavailable: " in html


def test_gaia_decisions_payload_carries_the_timeline_fields(tmp_path):
    # Provider-level pin: the decisions payload the timeline renders over
    # carries every field the marks need -- ts (a parseable instant), op,
    # target and outcome -- through the real caretaker.
    from datetime import datetime

    store, engine, data = _real_provider(tmp_path)
    engine.purge()
    decisions = data.gaia_decisions(limit=10)
    assert decisions["available"] is True
    assert decisions["entries"]
    for entry in decisions["entries"]:
        for field in ("ts", "op", "target", "outcome"):
            assert field in entry, field
        # The timestamp parses as an ISO instant: the axis can place it.
        datetime.fromisoformat(entry["ts"])
    ops = {entry["op"] for entry in decisions["entries"]}
    assert "purge" in ops


# -- feature 2: quarantine restore buttons ----------------------------------------------


def test_index_html_quarantine_rows_carry_a_confirmed_restore_button():
    html = studio.INDEX_HTML
    # Every quarantine row renders a restore button carrying its key.
    assert "quarantine-restore" in html
    assert 'data-key="' in html
    # The click performs the existing opt-in admin restore route -- the same
    # POST the admin mode ships, with the token header.
    assert '"/api/admin/gaia/restore"' in html
    assert "keys: [key]" in html
    # The confirmation step: the restore never happens on a single click.
    assert "confirm(" in html
    # The token is read at runtime (the system view's input or a prompt),
    # never baked into the source: the JS reads it from the input/prompt.
    assert '#admin-token' in html
    assert "window.prompt(" in html
    # The self-contained page rule still holds: no network asset crept in.
    assert "http://" not in html.replace("http://www.w3.org", "")


def test_quarantine_restore_button_route_is_the_opt_in_admin_mutation(tmp_path):
    # The button's route is the existing allowlisted admin mutation: without
    # admin mode the POST stays refused (405), and with a valid token the
    # restore performs the caretaker's own restore -- the button changes no
    # server behavior, it only wires the existing action into the UI.
    store, engine, data = _real_provider(tmp_path)
    engine.purge()  # ep-old quarantined
    httpd, port = _serve(data)  # read-only mode: no admin
    try:
        status, payload = _raw_request(
            port, "POST", "/api/admin/gaia/restore",
            body='{"keys": ["ep-old"]}',
        )
        assert status == 405
        assert payload["error"]
    finally:
        httpd.shutdown()
        httpd.server_close()
    httpd, port = _serve_admin(data)
    token = httpd.admin.token
    try:
        status, payload = _raw_request(
            port, "POST", "/api/admin/gaia/restore",
            headers={"X-Rhizoma-Admin-Token": token},
            body='{"keys": ["ep-old"]}',
        )
        assert status == 200
        assert payload["restored"] == ["ep-old"]
    finally:
        httpd.shutdown()
        httpd.server_close()


# -- feature 3: the two-step plan preview before apply -----------------------------------


def test_gaia_plan_preview_is_read_only_and_names_the_op(tmp_path):
    store, engine, data = _real_provider(tmp_path)
    engine.purge()  # the state dir now exists; ep-old quarantined
    rows_before = store.stats().rows
    plan = data.gaia_plan_preview("purge")
    assert plan["available"] is True
    assert plan["op"] == "purge"
    assert plan["preview"] is True
    assert plan["store_mutated"] is False
    assert plan["note"]
    # The plan shows what the op would act on: the review findings.
    assert "counts" in plan
    assert "low_retention" in plan["counts"]
    # Read-only: the store and the caretaker's applied state are unchanged
    # by the preview itself.
    assert store.stats().rows == rows_before
    assert engine.status()["counters"]["purged"] == 1  # only the earlier purge
    # An op outside the allowlist refuses loudly at the provider seam.
    with pytest.raises(ValueError):
        data.gaia_plan_preview("expire")


def test_gaia_plan_preview_route_over_http(tmp_path):
    store, engine, data = _real_provider(tmp_path)
    engine.purge()
    httpd, port = _serve(data)  # the preview is a read-only GET: no admin needed
    try:
        status, payload = _raw_request(port, "GET", "/api/admin/gaia/preview?op=purge")
        assert status == 200
        assert payload["available"] is True
        assert payload["op"] == "purge"
        assert payload["preview"] is True
        assert payload["store_mutated"] is False
        # A missing or unknown op: 400 naming the allowlist.
        status, payload = _raw_request(port, "GET", "/api/admin/gaia/preview")
        assert status == 400
        assert payload["error"]
        status, payload = _raw_request(port, "GET", "/api/admin/gaia/preview?op=expire")
        assert status == 400
        assert "cure" in payload["error"]
        # The preview is not a mutation: POST stays refused even with a
        # valid token (the allowlist is unchanged).
        status, payload = _raw_request(
            port, "POST", "/api/admin/gaia/preview?op=purge",
            body='{"op": "purge"}',
        )
        assert status == 405
    finally:
        httpd.shutdown()
        httpd.server_close()
    # Without gaia state the preview reports the honest unavailable.
    httpd, port = _serve(_data(tmp_path))
    try:
        status, payload = _raw_request(port, "GET", "/api/admin/gaia/preview?op=cure")
        assert status == 200
        assert payload["available"] is False
        assert payload["reason"]
    finally:
        httpd.shutdown()
        httpd.server_close()


def test_admin_token_never_appears_in_the_served_html_or_js(tmp_path):
    # The served page carries the whole app (HTML + inline JS): the
    # per-session admin token must never appear in it -- the UI reads the
    # token from the password input or a prompt at runtime only. The
    # existing non-leak pin covers the JSON GET responses; this pins the
    # page body itself.
    store, engine, data = _real_provider(tmp_path)
    engine.purge()
    httpd, port = _serve_admin(data)
    token = httpd.admin.token
    try:
        status, _content_type, body = _get(port, "/")
        assert status == 200
        assert token not in body.decode("utf-8")
        # The header NAME is documented in the page (it is not a secret);
        # the token VALUE is not.
        assert "X-Rhizoma-Admin-Token" in body.decode("utf-8")
    finally:
        httpd.shutdown()
        httpd.server_close()


def test_index_html_apply_is_two_step_preview_then_confirm():
    html = studio.INDEX_HTML
    # The preview step: a button fetching the read-only plan-preview route.
    assert 'id="admin-preview"' in html
    assert "/api/admin/gaia/preview" in html
    # The confirm step: the apply button performs the POST only after a
    # preview rendered (the confirm button starts hidden).
    assert 'id="admin-apply"' in html
    assert "confirm apply" in html
    assert 'id="admin-apply" style="display:none"' in html
    # The preview panel renders the plan and the confirm button appears with
    # it; the apply POST itself is unchanged (same route, same token header).
    assert "function planPreviewPanel(plan)" in html
    assert "store_mutated" in html
    assert '"/api/admin/gaia/apply"' in html
    # The self-contained page rule still holds: no network asset crept in.
    assert "http://" not in html.replace("http://www.w3.org", "")


# --- explorer proposal item 3: visual timeline + deterministic graph --------------------
#
# Item 3 of the explorer proposal, all additive UI over the existing
# read-only payloads (no route or JSON shape changes): (1) a visual month
# timeline -- inline-SVG month buckets over the timeline payload, porting
# the GPUI crate's 12-month strip semantics (state.rs: month buckets with
# heat counts and closed-month marks), where clicking a bucket filters the
# episode view to that month with a client-side filter over the loaded
# page; (2) a deterministic inline-SVG graph layout -- the RadialRings math
# of gpui-memory-view/src/layout.rs ported closed-form (no RNG, no external
# libs), nodes positioned by the layout, edges drawn as curves, a node click
# opening the structured detail through the existing showDetail, and the
# two tables kept available behind a table/graph toggle.

def _extract_js_function(script, name):
    """The source of one top-level ``function name(...)`` by brace matching.

    The extracted render functions carry no braces in their strings, regexes
    or comments, so a plain brace count finds their end.
    """
    marker = "function " + name + "("
    start = script.index(marker)
    depth = 0
    for index in range(script.index("{", start), len(script)):
        char = script[index]
        if char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                return script[start:index + 1]
    raise AssertionError(f"unbalanced braces in function {name}")


def _extract_js_const(script, name):
    """The source of one top-level ``const NAME = ...;`` declaration."""
    marker = "const " + name + " = "
    start = script.index(marker)
    end = script.index(";", start)
    return script[start:end + 1]


def test_index_html_timeline_strip_buckets_months_with_heat_and_closed_marks():
    html = studio.INDEX_HTML
    # The month buckets port the GPUI strip semantics (state.rs): 12 month
    # cells starting at the earliest created month, heat counts, closed
    # months marked (the × and a dashed outline).
    assert "function monthKeyOf(value)" in html
    assert "function monthBuckets(rows, closedKeys)" in html
    assert "function timelineStrip(cells)" in html
    # The crate's month names (state.rs MONTH_NAMES).
    assert '"ene", "feb", "mar", "abr", "may", "jun"' in html
    # The closed-month mark: the × and the dashed outline.
    assert "×" in html
    assert "stroke-dasharray" in html
    # The strip renders in the timeline view over the existing payloads
    # (/api/timeline rows + /api/graph edges' invalid_at for closed months).
    assert "timelineStrip(cells)" in html
    assert "monthKeyOf(edge.invalid_at)" in html
    # Month click filters the episode view: the state carries the month and
    # the episodes view filters the loaded page client-side (the route and
    # its JSON shape stay unchanged).
    assert 'data-month="' in html
    assert 'epState = { q: "", tag: "", offset: 0, month: cell.dataset.month };' in html
    assert "epState.month" in html
    assert 'id="ep-month-clear"' in html
    # The self-contained page rule still holds: no network asset crept in.
    assert "http://" not in html.replace("http://www.w3.org", "")


def test_timeline_and_graph_payloads_feed_the_month_strip(tmp_path):
    # Provider-level pin: the strip renders over the existing payloads --
    # the timeline rows carry created_at (the bucket input) and the graph
    # edges carry invalid_at (the closed-month input).
    graph_path = tmp_path / "memory_graph.sqlite3"
    graph = MemoryGraph(graph_path)
    graph.add("ep-1", "ep-2", "mentions", weight=0.9,
              invalid_at="2026-02-15T00:00:00+00:00")
    graph.close()
    data = _data(tmp_path, graph_path=graph_path)
    timeline = data.timeline()
    assert [row["id"] for row in timeline] == ["ep-1", "ep-2"]
    assert timeline[0]["created_at"].startswith("2026-01")
    assert timeline[1]["created_at"].startswith("2026-02")
    edges = data.graph()["edges"]
    assert len(edges) == 1
    assert edges[0]["invalid_at"] == "2026-02-15T00:00:00+00:00"


def test_index_html_graph_view_is_a_deterministic_svg_with_a_table_toggle():
    html = studio.INDEX_HTML
    # The deterministic layout ports layout.rs RadialRings: the crate's own
    # constants (artboard 02 centre, ring radii) and formulas (the per-ring
    # angle spread, the 36%-toward-centre edge control, the node radius).
    assert "function graphLayout(nodes)" in html
    assert "function graphEdgeControl(from, to)" in html
    assert "function graphNodeRadius(salience)" in html
    assert "function graphSvg(nodes, edges)" in html
    assert "GRAPH_CENTER = [412, 352]" in html
    assert "GRAPH_RING_RADIUS = [58, 100, 148, 196, 240, 282]" in html
    assert "0.36" in html
    # Node/edge elements: circles for the nodes, quadratic-curve paths for
    # the edges; the node click opens the structured detail (showDetail).
    assert 'class="graph-node"' in html
    assert 'class="graph-edge"' in html
    assert "showDetail(node.dataset.id)" in html
    # The tables stay available behind the toggle: nothing is lost.
    assert 'data-mode="graph"' in html
    assert 'data-mode="table"' in html
    assert "graphMode" in html
    # Determinism: no RNG anywhere in the page script.
    script = html.split("<script>", 1)[1].rsplit("</script>", 1)[0]
    assert "Math.random" not in script
    # The self-contained page rule still holds: no network asset crept in.
    assert "http://" not in html.replace("http://www.w3.org", "")


def test_index_html_visualizations_render_deterministically():
    # The determinism pin: the pure render functions are extracted from the
    # inline script and run twice over the same payload under node -- the
    # same payload must render byte-identical markup (closed-form layout,
    # no RNG, no time-based jitter).
    import shutil
    import subprocess
    import tempfile

    html = studio.INDEX_HTML
    script = html.split("<script>", 1)[1].rsplit("</script>", 1)[0]
    names = [
        "esc", "monthKeyOf", "monthBuckets", "timelineStrip",
        "graphLayout", "graphEdgeControl", "graphNodeRadius", "graphSvg",
    ]
    consts = [
        "MONTH_NAMES", "GRAPH_VIEWBOX", "GRAPH_CENTER", "GRAPH_RING_RADIUS",
    ]
    chunks = [_extract_js_const(script, name) for name in consts]
    chunks += [_extract_js_function(script, name) for name in names]
    payload = """
const nodes = [
  { id: "ep-1", title: "Deployment" },
  { id: "ep-2", title: "Scaling" },
  { id: "ep-3", title: "Unparseable" },
];
const edges = [
  { src: "ep-1", dst: "ep-2", kind: "mentions", weight: 0.9,
    invalid_at: "2026-02-15T00:00:00+00:00" },
  { src: "ep-2", dst: "ep-3", kind: "cites", weight: 0.4, invalid_at: null },
];
const rows = [
  { id: "ep-1", created_at: "2026-01-05T00:00:00+00:00" },
  { id: "ep-2", created_at: "2026-02-01T00:00:00+00:00" },
  { id: "ep-3", created_at: "not-a-date" },
];
const closed = new Set(["2026-02"]);
const cells = monthBuckets(rows, closed);
const firstStrip = timelineStrip(cells);
const secondStrip = timelineStrip(monthBuckets(rows, closed));
const firstGraph = graphSvg(nodes, edges);
const secondGraph = graphSvg(nodes, edges);
if (firstStrip !== secondStrip) { console.error("strip render differs"); process.exit(1); }
if (firstGraph !== secondGraph) { console.error("graph render differs"); process.exit(1); }
if (!firstGraph.includes("<circle") || !firstGraph.includes("<path")) {
  console.error("graph svg missing node/edge elements"); process.exit(1);
}
if (!firstStrip.includes("month-cell") || !firstStrip.includes("×")) {
  console.error("strip missing cells or the closed mark"); process.exit(1);
}
// The buckets follow the state.rs semantics: 12 cells from the earliest
// month, heat counts, the unparseable row in no cell, the closed month
// marked, zeros real zeros.
if (cells.length !== 12) { console.error("expected 12 cells"); process.exit(1); }
if (cells[0].key !== "2026-01" || cells[0].count !== 1 || cells[0].closed) {
  console.error("bucket 2026-01 wrong"); process.exit(1);
}
if (cells[1].key !== "2026-02" || cells[1].count !== 1 || !cells[1].closed) {
  console.error("bucket 2026-02 wrong"); process.exit(1);
}
if (cells[11].count !== 0) { console.error("zeros must be real zeros"); process.exit(1); }
console.log("ok");
"""
    node = shutil.which("node")
    if node is None:
        pytest.skip("node is not available for the determinism check")
    with tempfile.NamedTemporaryFile(
        "w", suffix=".js", delete=False
    ) as handle:
        handle.write("\n".join(chunks) + "\n" + payload)
        path = handle.name
    try:
        result = subprocess.run(
            [node, path], capture_output=True, text=True, check=False
        )
        assert result.returncode == 0, result.stderr
        assert "ok" in result.stdout
    finally:
        Path(path).unlink(missing_ok=True)
