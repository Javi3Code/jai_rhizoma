"""The headless store bridge of ``rhiz export-view``: ``--store PATH`` and the
configured-store fallback (the Studio↔GPUI bridge, Python side).

Spec: the GPUI demo's ``--fixture`` consumes a ``rhizoma-view/1`` document
without Studio running. ``export-view`` gains a store mode: ``--store PATH``
-- or, with no source flag, the configured ``localStorePath`` (the standalone
uniformity the backup/restore verbs use) -- reads the LocalStore's rows
read-only through the same additive seam Studio's export route uses
(``SqliteStoreView.rows`` -> ``memory_view_export.export_store_rows``),
validates the document through the exporter's own validation, and writes it
atomically to ``--out``. The records/demo sources keep their pinned behavior
(tests/test_jai_cli.py owns those pins and stays untouched); ``--store`` and
``--from-file``/``--demo`` are mutually exclusive (usage error, exit 2).

Every test runs through ``main(argv)``; every path is a ``tmp_path``; the
environment starts clean (no standalone store configured, HOME in a temp
directory), so the host environment never decides what these tests resolve.
"""

import hashlib
import json
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
SRC = REPO / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import rhizoma_cli  # noqa: E402

from local_store import LocalStore  # noqa: E402
from memory_stack import Observation  # noqa: E402
from memory_view_export import SCHEMA_ID, export_graph  # noqa: E402

# The environment knobs this surface reads: the standalone store and the
# settings chain behind it (audit-v020 S4). Every test starts with none of
# them set, so the host environment never decides what these tests resolve.
CLEAN_ENV_KEYS = (
    "RHIZOMA_LOCAL_STORE_PATH",
    "RHIZOMA_SETTINGS",
    "SMART_RETRIEVAL_SETTINGS",
)


@pytest.fixture
def isolated_env(tmp_path, monkeypatch):
    """A clean environment: no standalone store configured, HOME in a temp dir."""
    for key in CLEAN_ENV_KEYS:
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("HOME", str(tmp_path / "cli-home"))
    return tmp_path


def _run(argv):
    """``main(argv)`` with the captured streams, as ``(code, out, err)``."""
    import contextlib
    import io

    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = rhizoma_cli.main(list(argv))
    return code, out.getvalue(), err.getvalue()


def _seed_store(db_path):
    """Two observations at *db_path*, through the store's own write path."""
    store = LocalStore(db_path)
    store.write(
        [
            Observation(
                id="note-deployment",
                title="Deployment",
                content="the product ships as a zero-dependency wheel",
                valid_from="2026-01-01T00:00:00+00:00",
                salience=0.5,
            ),
            Observation(
                id="note-scaling",
                title="Scaling",
                content="the scaling bench measures retrieval latency at size",
                valid_from="2026-01-02T00:00:00+00:00",
                salience=0.25,
            ),
        ]
    )
    store.close()
    return db_path


# --- the store bridge ---------------------------------------------------------


def test_export_view_store_flag_writes_the_store_document(isolated_env, tmp_path):
    db = _seed_store(tmp_path / "store.sqlite3")
    before = hashlib.sha256(db.read_bytes()).hexdigest()
    target = tmp_path / "view.json"
    code, out, err = _run(["export-view", "--out", str(target), "--store", str(db)])
    assert code == 0
    assert err == ""
    receipt = json.loads(out)
    assert set(receipt) == {
        "out", "schema", "nodes", "edges", "store", "store_existed",
    }
    assert receipt["out"] == str(target)
    assert receipt["schema"] == SCHEMA_ID
    assert receipt["nodes"] == 2
    assert receipt["edges"] == 0
    assert receipt["store"] == str(db)
    assert receipt["store_existed"] is True
    document = json.loads(target.read_text(encoding="utf-8"))
    # The document the exporter wrote must re-validate through the exporter's
    # own entry point -- the round trip the GPUI host relies on.
    graph = export_graph(document["nodes"], document["edges"])
    assert graph["schema"] == SCHEMA_ID
    assert len(graph["nodes"]) == receipt["nodes"]
    # Atomic write: no temp sibling left behind; read-only: the store is
    # untouched (the read travels the mode=ro view, never the writer).
    assert not target.with_name(target.name + ".tmp").exists()
    assert hashlib.sha256(db.read_bytes()).hexdigest() == before


def test_export_view_store_mode_uses_the_configured_store(
    isolated_env, tmp_path, monkeypatch
):
    db = _seed_store(tmp_path / "store.sqlite3")
    monkeypatch.setenv("RHIZOMA_LOCAL_STORE_PATH", str(db))
    target = tmp_path / "view.json"
    code, out, err = _run(["export-view", "--out", str(target)])
    assert code == 0
    assert err == ""
    receipt = json.loads(out)
    assert receipt["store"] == str(db)
    assert receipt["store_existed"] is True
    assert receipt["nodes"] == 2
    document = json.loads(target.read_text(encoding="utf-8"))
    assert document["schema"] == SCHEMA_ID
    assert len(document["nodes"]) == 2


def test_export_view_store_and_from_file_are_mutually_exclusive(isolated_env, tmp_path):
    db = _seed_store(tmp_path / "store.sqlite3")
    records = tmp_path / "records.json"
    records.write_text("[]", encoding="utf-8")
    target = tmp_path / "view.json"
    code, out, err = _run(
        [
            "export-view", "--out", str(target), "--store", str(db),
            "--from-file", str(records),
        ]
    )
    assert code == 2
    assert out == ""
    assert "mutually exclusive" in err
    assert not target.exists()
    code, out, err = _run(
        ["export-view", "--out", str(target), "--store", str(db), "--demo"]
    )
    assert code == 2
    assert out == ""
    assert "mutually exclusive" in err
    assert not target.exists()


def test_export_view_without_source_or_store_still_refuses(isolated_env, tmp_path):
    # The pre-bridge contract (tests/test_jai_cli.py pins the same shape):
    # no source and no configured store is a usage error naming the sources.
    code, out, err = _run(["export-view", "--out", str(tmp_path / "view.json")])
    assert code == 2
    assert out == ""
    assert "--from-file" in err or "--demo" in err
    assert not (tmp_path / "view.json").exists()


def test_export_view_store_mode_html(isolated_env, tmp_path):
    db = _seed_store(tmp_path / "store.sqlite3")
    target = tmp_path / "view.json"
    html = tmp_path / "view.html"
    code, out, err = _run(
        [
            "export-view", "--out", str(target), "--store", str(db),
            "--html", str(html),
        ]
    )
    assert code == 0
    assert err == ""
    receipt = json.loads(out)
    assert receipt["nodes"] == 2
    # The report keeps the same frozen keys with or without --html.
    assert set(receipt) == {
        "out", "schema", "nodes", "edges", "store", "store_existed",
    }
    assert html.is_file()
    assert "Deployment" in html.read_text(encoding="utf-8")


def test_export_view_store_missing_file_writes_an_empty_document(
    isolated_env, tmp_path
):
    # The seam's documented convention (SqliteStoreView): a missing file is
    # empty and creates nothing -- the bridge writes an empty valid document
    # and never seeds a store at the named path. A mistyped path must not
    # look like an empty store at the CLI surface: the warning names the
    # path, and the receipt carries the additive `store_existed` key.
    db = tmp_path / "absent.sqlite3"
    target = tmp_path / "view.json"
    code, out, err = _run(["export-view", "--out", str(target), "--store", str(db)])
    assert code == 0
    assert "warning" in err
    assert str(db) in err
    receipt = json.loads(out)
    assert receipt["store_existed"] is False
    assert receipt["nodes"] == 0 and receipt["edges"] == 0
    document = json.loads(target.read_text(encoding="utf-8"))
    assert document["schema"] == SCHEMA_ID
    assert document["nodes"] == [] and document["edges"] == []
    assert not db.exists()


def test_export_view_configured_store_missing_warns_too(
    isolated_env, tmp_path, monkeypatch
):
    # The same additive warning/key on the configured-store fallback: the
    # exit code and the empty-document convention stay unchanged.
    absent = tmp_path / "absent.sqlite3"
    monkeypatch.setenv("RHIZOMA_LOCAL_STORE_PATH", str(absent))
    target = tmp_path / "view.json"
    code, out, err = _run(["export-view", "--out", str(target)])
    assert code == 0
    assert "warning" in err
    assert str(absent) in err
    receipt = json.loads(out)
    assert receipt["store_existed"] is False
    assert receipt["nodes"] == 0 and receipt["edges"] == 0
    assert not absent.exists()