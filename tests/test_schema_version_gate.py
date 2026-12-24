"""Schema-version gate follow-up for perf-040 (S2): studio and the CLI accept
every version in ``local_store.SUPPORTED_SCHEMA_VERSIONS``.

T2 (commit 71c2b05) introduced ``OPTIMIZED_SCHEMA_VERSION`` (2) with
``SUPPORTED_SCHEMA_VERSIONS = (1, 2)``, but the studio read view
(``studio.SqliteStoreView``) and the CLI standalone gates
(``rhizoma_cli._local_store_report`` / ``_local_store_candidate_rows``) still
compared against ``SCHEMA_VERSION`` (1) only, so they refused a legitimate
version-2 store. These tests pin the widened gate through the public
interface only:

* a version-2 store (``quantize_vectors`` and ``compress_content`` enabled,
  the T2 API in ``src/local_store.py``) is accepted by the studio read path
  and by the CLI doctor/search paths -- no version refusal, rows readable.
  Scope note: this unit widens the version gates only. The studio's raw read
  view does not decode the optimized content/vector formats (it serves the
  stored column as-is); that decoding gap is reported to the parent as an
  open question, not silently fixed here;
* a version-1 store keeps being accepted on both surfaces (the widened gate
  preserves the previous behavior);
* an unknown-version store still refuses loudly on both surfaces, with the
  shipped refusal shape (``unsupported version <v>``).
"""

import contextlib
import io
import json
import os
import sqlite3
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
SRC = REPO / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import local_store  # noqa: E402
import rhizoma_cli  # noqa: E402
import rhizoma.surfaces.studio as studio  # noqa: E402
from local_store import (  # noqa: E402
    OPTIMIZED_SCHEMA_VERSION,
    SCHEMA_VERSION,
    SUPPORTED_SCHEMA_VERSIONS,
    LocalStore,
)

# The environment knobs the CLI reads for the standalone surface and the
# provider chain: every test starts from a clean slate, the way
# tests/test_standalone_mode.py does it.
SCRUB = (
    "RHIZOMA_LOCAL_STORE_PATH", "RHIZOMA_LOCAL_ONLY", "RHIZOMA_PROVIDER",
    "RHIZOMA_EMBED_BASE_URL", "RHIZOMA_EMBED_API_KEY", "RHIZOMA_EMBED_MODEL",
    "RHIZOMA_RERANK_BASE_URL", "RHIZOMA_RERANK_API_KEY", "RHIZOMA_RERANK_MODEL",
    "RHIZOMA_CANDIDATE_EXPANSION", "RHIZOMA_EXPANSION_POOL",
    "RHIZOMA_EXPANSION_LIMIT", "RHIZOMA_SETTINGS", "SMART_RETRIEVAL_SETTINGS",
    "JAI_CTX_LOCAL_ONLY", "JAI_CTX_PROVIDER",
    "NAN_ENGRAM_DB", "NAN_CANDIDATE_SOURCE", "NAN_USE_ENGRAM_CANDIDATES",
    "NAN_API_KEY", "NAN_EMBED_API_KEY", "NAN_PROVIDER", "NAN_BASE_URL",
    "NAN_EMBED_BASE_URL", "NAN_RERANK_BASE_URL",
    "NAN_CACHE_PATH", "NAN_RERANK_CACHE_PATH", "NAN_TELEMETRY_PATH",
    "NAN_MEMORY_GRAPH_PATH",
    "OPENAI_API_KEY", "OPENAI_BASE_URL",
)

# The seeded records: two deployment records share the query terms, one
# unrelated record does not (the same fixture shape the standalone suite uses).
_RECORDS = [
    {
        "id": "deploy-1",
        "title": "Deployment pipeline",
        "content": "the deployment pipeline runs a config check before release",
    },
    {
        "id": "deploy-2",
        "title": "Release config",
        "content": "deployment config lives in the pipeline settings",
    },
    {
        "id": "worktree-1",
        "title": "Worktree",
        "content": "git worktree keeps parallel checkouts isolated",
    },
]


@pytest.fixture
def cli_env(monkeypatch, tmp_path):
    """A scrubbed environment for an in-process ``rhiz`` CLI run."""
    for name in SCRUB:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("NAN_PROVIDER", "keyword")
    monkeypatch.setenv("NAN_CACHE_PATH", "off")
    monkeypatch.setenv("NAN_RERANK_CACHE_PATH", "off")
    monkeypatch.setenv("NAN_MEMORY_GRAPH_PATH", "off")
    monkeypatch.setenv("HOME", str(tmp_path / "cli-home"))
    return monkeypatch


def _run_cli(argv):
    """``rhizoma_cli.main(argv)`` with the captured streams, as ``(code, out, err)``."""
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = rhizoma_cli.main(list(argv))
    return code, out.getvalue(), err.getvalue()


def _seed_store(path, **flags):
    """A seeded LocalStore at *path* with the given T2 optimization flags."""
    store = LocalStore(path, **flags)
    store.write(_RECORDS)
    return store


def _seed_version_two_store(path):
    """A version-2 store: both T2 optimization flags enabled."""
    _seed_store(path, quantize_vectors=True, compress_content=True)
    assert _sqlite_version(path) == OPTIMIZED_SCHEMA_VERSION


def _seed_version_one_store(path):
    """A version-1 store: the default flags (the historical shape)."""
    _seed_store(path)
    assert _sqlite_version(path) == SCHEMA_VERSION


def _sqlite_version(path):
    conn = sqlite3.connect(path)
    try:
        return conn.execute("PRAGMA user_version").fetchone()[0]
    finally:
        conn.close()


def _stamp_version(path, version):
    conn = sqlite3.connect(path)
    conn.execute(f"PRAGMA user_version={version}")
    conn.commit()
    conn.close()


# --- the studio read path ---------------------------------------------------------


def test_studio_view_accepts_a_version_two_store(tmp_path):
    db = tmp_path / "store.sqlite3"
    _seed_version_two_store(db)
    view = studio.SqliteStoreView(db)
    # The gate, not the format: a version-2 store reads without the version
    # refusal (the raw view serves the stored column as-is; decoding the
    # optimized formats is out of this unit's scope).
    rows = view.rows()
    assert len(rows) == 3
    ids = {row["id"] for row in rows}
    assert ids == {"deploy-1", "deploy-2", "worktree-1"}
    one = view.row("deploy-1")
    assert one is not None
    stats = view.stats()
    assert stats["present"] is True
    assert stats["schema_version"] == OPTIMIZED_SCHEMA_VERSION
    assert stats["rows"] == 3


def test_studio_view_still_accepts_a_version_one_store(tmp_path):
    db = tmp_path / "store.sqlite3"
    _seed_version_one_store(db)
    view = studio.SqliteStoreView(db)
    rows = view.rows()
    assert len(rows) == 3
    stats = view.stats()
    assert stats["schema_version"] == SCHEMA_VERSION


def test_studio_view_refuses_an_unknown_version_loudly(tmp_path):
    db = tmp_path / "store.sqlite3"
    _seed_version_two_store(db)
    _stamp_version(db, 99)
    view = studio.SqliteStoreView(db)
    with pytest.raises(ValueError, match="unsupported version 99"):
        view.rows()


# --- the CLI doctor path -----------------------------------------------------------


def test_cli_doctor_accepts_a_version_two_store(cli_env, tmp_path):
    db = tmp_path / "store.sqlite3"
    _seed_version_two_store(db)
    cli_env.setenv("RHIZOMA_LOCAL_STORE_PATH", str(db))
    cli_env.setenv("RHIZOMA_LOCAL_ONLY", "1")
    cli_env.setenv("RHIZOMA_EMBED_BASE_URL", "http://127.0.0.1:8082/v1")
    cli_env.setenv("RHIZOMA_RERANK_BASE_URL", "http://127.0.0.1:8082/v1")

    code, out, err = _run_cli(["doctor", "--no-probe"])
    assert code == 0, err
    report = json.loads(out)
    store = report["local_store"]
    assert store["configured"] is True
    assert store["available"] is True
    assert store["observations"] == 3
    assert store["schema_version"] == OPTIMIZED_SCHEMA_VERSION
    assert report["ok"] is True


def test_cli_doctor_still_accepts_a_version_one_store(cli_env, tmp_path):
    db = tmp_path / "store.sqlite3"
    _seed_version_one_store(db)
    cli_env.setenv("RHIZOMA_LOCAL_STORE_PATH", str(db))
    cli_env.setenv("RHIZOMA_LOCAL_ONLY", "1")
    cli_env.setenv("RHIZOMA_EMBED_BASE_URL", "http://127.0.0.1:8082/v1")
    cli_env.setenv("RHIZOMA_RERANK_BASE_URL", "http://127.0.0.1:8082/v1")

    code, out, err = _run_cli(["doctor", "--no-probe"])
    assert code == 0, err
    report = json.loads(out)
    store = report["local_store"]
    assert store["available"] is True
    assert store["schema_version"] == SCHEMA_VERSION
    assert report["ok"] is True


def test_cli_doctor_refuses_an_unknown_version_loudly(cli_env, tmp_path):
    db = tmp_path / "store.sqlite3"
    _seed_version_two_store(db)
    _stamp_version(db, 99)
    cli_env.setenv("RHIZOMA_LOCAL_STORE_PATH", str(db))
    cli_env.setenv("RHIZOMA_LOCAL_ONLY", "1")
    cli_env.setenv("RHIZOMA_EMBED_BASE_URL", "http://127.0.0.1:8082/v1")
    cli_env.setenv("RHIZOMA_RERANK_BASE_URL", "http://127.0.0.1:8082/v1")

    code, out, err = _run_cli(["doctor", "--no-probe"])
    # The report is still emitted and the exit code names the failure.
    assert code == 1
    report = json.loads(out)
    store = report["local_store"]
    assert store["configured"] is True
    assert store["available"] is False
    assert "unsupported version 99" in store["detail"]
    assert report["ok"] is False
    assert err != ""


# --- the CLI search path -----------------------------------------------------------


def test_cli_search_ranks_a_version_two_store(cli_env, tmp_path):
    db = tmp_path / "store.sqlite3"
    _seed_version_two_store(db)
    cli_env.setenv("RHIZOMA_LOCAL_STORE_PATH", str(db))
    cli_env.setenv("RHIZOMA_LOCAL_ONLY", "1")
    cli_env.setenv("NAN_ENGRAM_DB", str(tmp_path / "missing-engram.db"))

    code, out, err = _run_cli(["search", "--query", "deployment pipeline config"])
    assert code == 0, err
    assert err == ""
    results = json.loads(out)
    assert results, "a version-2 store must be a candidate pool, never a refusal"
    ids = {row["id"] for row in results}
    assert {"deploy-1", "deploy-2"} <= ids
    assert "worktree-1" not in ids
    assert all(row["provider"] == "keyword" for row in results)


def test_cli_search_refuses_an_unknown_version_loudly(cli_env, tmp_path):
    db = tmp_path / "store.sqlite3"
    _seed_version_two_store(db)
    _stamp_version(db, 99)
    cli_env.setenv("RHIZOMA_LOCAL_STORE_PATH", str(db))
    cli_env.setenv("RHIZOMA_LOCAL_ONLY", "1")

    code, out, err = _run_cli(["search", "--query", "deployment"])
    assert code == 1
    assert out == ""
    assert "standalone local store is unavailable" in err
    assert "unsupported version 99" in err