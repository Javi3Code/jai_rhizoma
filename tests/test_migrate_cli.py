"""``rhiz migrate`` -- import external memory exports (memory-migration T2, S1).

Spec: ``odd/tasks/memory-migration.md`` T2 (S1). The migration verb reads an
external export file (JSON array, JSONL or Markdown ``## `` sections), runs
the records through the deterministic T1 adapter (``memory_migration``), and
writes every kept record through the existing remember validation/journal
path (secret filter + append-only undo journal) into a version-1 LocalStore,
so migrated memories are indistinguishable from natively remembered ones and
are undoable. The run records an import manifest as a versioned sidecar kind
(``memory_backup``), so backup/restore validates it.

These tests pin the CLI contract through ``subprocess`` -- the real entry
point -- with ``stdin=DEVNULL`` and a hard timeout, so no test can ever hang
on a prompt. Every run uses a temporary store under ``tmp_path`` and a clean
environment: no test touches ``~/.engram``, the real settings chain or the
network.
"""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
SRC = REPO / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import memory_backup  # noqa: E402

from local_store import LocalStore  # noqa: E402

# The environment knobs this repository reads; every test starts with none of
# them set, so the host environment never decides what these tests resolve
# (the same discipline tests/test_remember.py applies).
CLEAN_ENV_KEYS = (
    "NAN_API_KEY", "OPENAI_API_KEY", "NAN_BASE_URL", "OPENAI_BASE_URL",
    "NAN_PROVIDER", "JAI_CTX_PROVIDER", "JAI_CTX_MODE", "JAI_CTX_LOCAL_ONLY",
    "JAI_CTX_STRICT", "NAN_STRICT", "NAN_MEMORY_GRAPH_PATH",
    "JAI_CTX_WIKI_PATH", "JAI_CTX_SIDECAR_PATH", "NAN_INVALIDATIONS_PATH",
    "RHIZOMA_PROVIDER", "RHIZOMA_MODE", "RHIZOMA_LOCAL_ONLY",
    "RHIZOMA_STRICT", "RHIZOMA_WIKI_PATH", "RHIZOMA_SIDECAR_PATH",
    "JAI_CTX_EMBEDDING_CACHE_PATH", "NAN_EMBEDDING_CACHE_PATH",
    "RHIZOMA_SETTINGS", "SMART_RETRIEVAL_SETTINGS",
    "RHIZOMA_EMBED_BASE_URL", "JAI_CTX_EMBED_BASE_URL", "NAN_EMBED_BASE_URL",
    "RHIZOMA_EMBED_API_KEY", "JAI_CTX_EMBED_API_KEY", "NAN_EMBED_API_KEY",
    "RHIZOMA_EMBED_MODEL", "JAI_CTX_EMBED_MODEL", "NAN_EMBED_MODEL",
    "RHIZOMA_RERANK_BASE_URL", "JAI_CTX_RERANK_BASE_URL", "NAN_RERANK_BASE_URL",
    "RHIZOMA_RERANK_API_KEY", "JAI_CTX_RERANK_API_KEY", "NAN_RERANK_API_KEY",
    "RHIZOMA_RERANK_MODEL", "JAI_CTX_RERANK_MODEL", "NAN_RERANK_MODEL",
    "RHIZOMA_TIMEOUT", "JAI_CTX_TIMEOUT", "NAN_TIMEOUT",
    "RHIZOMA_MAX_RETRIES", "JAI_CTX_MAX_RETRIES", "NAN_MAX_RETRIES",
    "RHIZOMA_MAX_RETRY_WAIT", "JAI_CTX_MAX_RETRY_WAIT", "NAN_MAX_RETRY_WAIT",
    "RHIZOMA_WORKSPACE", "RHIZOMA_TOOL_DENY",
    "RHIZOMA_LOCAL_STORE_PATH", "NAN_ENGRAM_DB",
)

# The subprocess timeout: the CLI is offline and stdlib-only, so a run that
# produces nothing within this window is a hang, not work.
TIMEOUT = 60


def _clean_env(overrides=None):
    """The host environment minus every knob this repository reads."""
    env = {
        key: value
        for key, value in os.environ.items()
        if key not in CLEAN_ENV_KEYS
    }
    if overrides:
        env.update(overrides)
    return env


def _run(argv, env=None):
    """``rhiz <argv>`` as a subprocess: stdin closed, hard timeout, captured."""
    result = subprocess.run(
        [sys.executable, "-m", "rhizoma_cli", *argv],
        cwd=str(SRC),
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=TIMEOUT,
        env=_clean_env(env),
    )
    return result


def _write_export(tmp_path, name, text):
    path = tmp_path / name
    path.write_text(text, encoding="utf-8")
    return str(path)


def _migrate_argv(source, store, *extra):
    return ["migrate", "--from", source, "--store", store, *extra]


# --- JSON array import -------------------------------------------------------


def test_json_array_import_writes_records(tmp_path):
    export = _write_export(
        tmp_path,
        "export.json",
        json.dumps([
            {
                "id": "ext-1",
                "title": "First external memory",
                "content": "The product ships as a zero-dependency wheel.",
                "tags": ["release", "packaging"],
                "created_at": "2026-01-01T00:00:00+00:00",
            },
            {
                "id": "ext-2",
                "content": "The local store is version 1 and refuses unknown versions.",
                "source": "legacy-notes",
            },
        ]),
    )
    store_path = str(tmp_path / "store.sqlite3")
    result = _run(_migrate_argv(export, store_path, "--type", "knowledge"))
    assert result.returncode == 0, result.stderr
    report = json.loads(result.stdout)
    assert report["command"] == "migrate"
    assert report["kept"] == 2
    assert report["invalidated"] == 0
    assert report["skipped_blank"] == 0
    assert report["store"] == store_path

    store = LocalStore(store_path)
    first = store.read("ext-1")
    assert len(first) == 1
    assert first[0].content == "The product ships as a zero-dependency wheel."
    assert first[0].title == "First external memory"
    assert "release" in first[0].tags
    assert first[0].valid_from == "2026-01-01T00:00:00+00:00"
    second = store.read("ext-2")
    assert len(second) == 1
    assert second[0].source == "legacy-notes"
    # The record's type and scope ride the metadata column, like remember.
    metadata = store.metadata("ext-1")
    assert metadata is not None
    assert metadata["type"] == "knowledge"


# --- JSONL import -------------------------------------------------------------


def test_jsonl_import_writes_records(tmp_path):
    lines = [
        json.dumps({"id": "jl-1", "content": "One JSONL memory."}),
        json.dumps({"id": "jl-2", "content": "Another JSONL memory."}),
    ]
    export = _write_export(tmp_path, "export.jsonl", "\n".join(lines) + "\n")
    store_path = str(tmp_path / "store.sqlite3")
    result = _run(_migrate_argv(export, store_path))
    assert result.returncode == 0, result.stderr
    report = json.loads(result.stdout)
    assert report["kept"] == 2
    store = LocalStore(store_path)
    assert len(store.read("jl-1")) == 1
    assert len(store.read("jl-2")) == 1


# --- Markdown import ----------------------------------------------------------


def test_markdown_import_writes_records(tmp_path):
    export = _write_export(
        tmp_path,
        "notes.md",
        "# Notes\n\nIntro text before the first section is not a record.\n\n"
        "## First Note\n\nThe first note body.\n\nSecond line of the body.\n\n"
        "## Second Note\n\nThe second note body.\n",
    )
    store_path = str(tmp_path / "store.sqlite3")
    result = _run(_migrate_argv(export, store_path))
    assert result.returncode == 0, result.stderr
    report = json.loads(result.stdout)
    assert report["kept"] == 2
    # Markdown records carry no id: the adapter derives a deterministic one,
    # so the rows are read through the store's public surface below.
    import sqlite3

    connection = sqlite3.connect(store_path)
    try:
        rows = connection.execute(
            "SELECT title, content FROM observations ORDER BY title"
        ).fetchall()
    finally:
        connection.close()
    assert [title for title, _ in rows] == ["First Note", "Second Note"]
    assert rows[0][1] == "The first note body.\n\nSecond line of the body."
    # The exact body shape is pinned by the dedicated test below.


def test_markdown_record_bodies_and_titles(tmp_path):
    export = _write_export(
        tmp_path,
        "notes.md",
        "## Alpha\n\nalpha body line one\nalpha body line two\n\n"
        "## Beta\n\nbeta body\n",
    )
    store_path = str(tmp_path / "store.sqlite3")
    result = _run(_migrate_argv(export, store_path))
    assert result.returncode == 0, result.stderr
    report = json.loads(result.stdout)
    assert report["kept"] == 2
    # The derived ids are not the headings, so every row is read through the
    # store's table: titles are the headings, bodies the section content.
    import sqlite3

    connection = sqlite3.connect(store_path)
    try:
        rows = connection.execute(
            "SELECT title, content FROM observations ORDER BY title"
        ).fetchall()
    finally:
        connection.close()
    assert [title for title, _ in rows] == ["Alpha", "Beta"]
    assert rows[0][1] == "alpha body line one\nalpha body line two"
    assert rows[1][1] == "beta body"


# --- secret filter: refused, nothing written ----------------------------------


def test_secret_filtered_record_refused(tmp_path):
    export = _write_export(
        tmp_path,
        "export.json",
        json.dumps([
            {"id": "ok-1", "content": "A benign memory."},
            {
                "id": "bad-1",
                "content": "sk-proj-abc123def456ghi789jkl012mno345",
            },
        ]),
    )
    store_path = str(tmp_path / "store.sqlite3")
    result = _run(_migrate_argv(export, store_path))
    assert result.returncode == 1
    assert "secret patterns" in result.stderr
    # Fail closed: the refusal names categories only, never the fragment.
    assert "sk-proj" not in result.stderr
    # Nothing was written: no store, no journal.
    assert not Path(store_path).exists()
    assert not Path(store_path + ".undo.jsonl").exists()
    assert not Path(store_path + ".import-manifest.json").exists()


# --- undo journal ---------------------------------------------------------------


def test_undo_journal_written_and_reversible(tmp_path):
    export = _write_export(
        tmp_path,
        "export.json",
        json.dumps([{"id": "undo-1", "content": "A memory to undo."}]),
    )
    store_path = str(tmp_path / "store.sqlite3")
    result = _run(_migrate_argv(export, store_path))
    assert result.returncode == 0, result.stderr

    journal_path = Path(store_path + ".undo.jsonl")
    assert journal_path.is_file()
    entries = [
        json.loads(line)
        for line in journal_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(entries) == 1
    entry = entries[0]
    assert entry["kind"] == "remember"
    assert entry["key"] == "undo-1"
    assert entry["seq"] == 1
    assert entry["before"] is None  # a new key: the create-inverse
    assert entry["after"]["id"] == "undo-1"
    assert entry["after"]["content"] == "A memory to undo."

    # The migrated write is undoable through the shipped remember --undo.
    undo = _run(["remember", "--undo", "--store", store_path])
    assert undo.returncode == 0, undo.stderr
    undo_report = json.loads(undo.stdout)
    assert undo_report["undone"] is True
    assert undo_report["key"] == "undo-1"
    assert not LocalStore(store_path).read("undo-1")


# --- import manifest sidecar -----------------------------------------------------


def test_manifest_sidecar_written_and_version_detected(tmp_path):
    export = _write_export(
        tmp_path,
        "export.json",
        json.dumps([
            {"id": "m-1", "content": "First."},
            {"id": "m-2", "content": "Second."},
        ]),
    )
    store_path = str(tmp_path / "store.sqlite3")
    result = _run(_migrate_argv(export, store_path))
    assert result.returncode == 0, result.stderr

    manifest_path = Path(store_path + ".import-manifest.json")
    assert manifest_path.is_file()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["version"] == memory_backup.IMPORT_MANIFEST_VERSION
    assert manifest["source"] == export
    assert manifest["store"] == store_path
    assert manifest["kept"] == 2
    assert manifest["invalidated"] == 0
    assert manifest["skipped_blank"] == 0
    assert sorted(manifest["records"]) == ["m-1", "m-2"]
    assert isinstance(manifest["migrated_at"], str) and manifest["migrated_at"]

    # The registered kind validates the manifest through the sidecar registry.
    assert memory_backup.detect_sidecar_version("import_manifest", manifest) == 1
    migrated = memory_backup.migrate_sidecar("import_manifest", manifest)
    assert migrated == manifest
    # An unknown version is a loud refusal, never a silent empty.
    damaged = dict(manifest, version=999)
    with pytest.raises(memory_backup.UnsupportedSidecarVersionError):
        memory_backup.detect_sidecar_version("import_manifest", damaged)


def test_manifest_records_invalidated_and_blank_counts(tmp_path):
    # Two near-identical records collapse (one invalidated); one record has no
    # content (skipped blank).
    same = "The quick brown fox jumps over the lazy dog near the river bank."
    export = _write_export(
        tmp_path,
        "export.json",
        json.dumps([
            {"id": "dup-a", "content": same},
            {"id": "dup-b", "content": same},
            {"id": "blank-1", "title": "No content here"},
        ]),
    )
    store_path = str(tmp_path / "store.sqlite3")
    result = _run(_migrate_argv(export, store_path))
    assert result.returncode == 0, result.stderr
    report = json.loads(result.stdout)
    assert report["kept"] == 1
    assert report["invalidated"] == 1
    assert report["skipped_blank"] == 1

    manifest = json.loads(
        Path(store_path + ".import-manifest.json").read_text(encoding="utf-8")
    )
    assert manifest["kept"] == 1
    assert manifest["invalidated"] == 1
    assert manifest["skipped_blank"] == 1
    assert manifest["records"] == ["dup-a"] or manifest["records"] == ["dup-b"]


# --- blank content: fail closed per record, never crash the batch ----------------


def test_blank_content_record_excluded_without_crash(tmp_path):
    export = _write_export(
        tmp_path,
        "export.json",
        json.dumps([
            {"id": "keep-1", "content": "A real memory."},
            {"id": "blank-1", "content": ""},
            {"id": "blank-2", "title": "Only a title"},
            {"id": "keep-2", "content": "Another real memory."},
        ]),
    )
    store_path = str(tmp_path / "store.sqlite3")
    result = _run(_migrate_argv(export, store_path))
    assert result.returncode == 0, result.stderr
    report = json.loads(result.stdout)
    assert report["kept"] == 2
    assert report["skipped_blank"] == 2
    store = LocalStore(store_path)
    assert len(store.read("keep-1")) == 1
    assert len(store.read("keep-2")) == 1
    assert not store.read("blank-1")
    assert not store.read("blank-2")


# --- usage ------------------------------------------------------------------------


def test_missing_from_is_a_usage_error(tmp_path):
    store_path = str(tmp_path / "store.sqlite3")
    result = _run(["migrate", "--store", store_path])
    assert result.returncode == 2


def test_missing_store_is_a_usage_error(tmp_path):
    export = _write_export(
        tmp_path, "export.json", json.dumps([{"id": "x", "content": "y"}])
    )
    result = _run(["migrate", "--from", export])
    assert result.returncode == 2
    assert "--store" in result.stderr or "localStorePath" in result.stderr