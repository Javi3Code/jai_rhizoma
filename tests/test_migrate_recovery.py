"""``rhiz migrate`` -- the recoverable migration path (consolidation T4b, S5).

Spec: ``odd/tasks/consolidation-guarantees.md`` T4 (S5): a crash mid-migration
must leave the store either fully migrated or cleanly at the pre-migration
state, with a deterministic, documented recovery path. The implementation is
a staging marker (``<store>.migrate-staging.json``) written before any
mutation, carrying the full plan (source, counts, the journaled entries and
the journal line count before the run); ``rhiz migrate --resume`` -- or a
re-run of the same export -- completes the interrupted run (the batched
write committed: the manifest is rewritten, the marker removed) or rolls it
back (the batch never committed: the journal is rolled back to the run's
starting line count, verified against the plan, and the marker removed).

The interruption is simulated in-process by raising from inside the migration
between the staging step and completion -- exactly the window a crash leaves
the marker behind. Every test runs over a temporary store and a clean
environment: no test touches ``~/.engram``, the real settings chain or the
network.
"""

import io
import json
import os
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
SRC = REPO / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import rhizoma_cli  # noqa: E402

from local_store import LocalStore  # noqa: E402

# The offline scrub list the repository's retriever fixtures share
# (tests/_offline_env.py), plus the CLI knobs the remember/migrate suites
# scrub: every test starts with none of them set.
from _offline_env import OFFLINE_RETRIEVER_ENV  # noqa: E402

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


@pytest.fixture
def migrate_env(tmp_path, monkeypatch):
    """A clean environment over a temporary store directory."""
    for key in CLEAN_ENV_KEYS + OFFLINE_RETRIEVER_ENV:
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("HOME", str(tmp_path / "migrate-home"))
    monkeypatch.setenv("NAN_MEMORY_GRAPH_PATH", "off")
    monkeypatch.setenv("JAI_CTX_SIDECAR_PATH", str(tmp_path / "provenance.json"))
    monkeypatch.setenv("RHIZOMA_LOCAL_STORE_PATH", str(tmp_path / "store.sqlite3"))
    monkeypatch.setenv("RHIZOMA_WORKSPACE", str(tmp_path))
    return tmp_path


def _run(argv):
    """``main(argv)`` with the captured streams, as ``(code, out, err)``."""
    import contextlib

    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = rhizoma_cli.main(list(argv))
    return code, out.getvalue(), err.getvalue()


def _store_path(tmp_path):
    return tmp_path / "store.sqlite3"


def _staging_path(tmp_path):
    return tmp_path / "store.sqlite3.migrate-staging.json"


def _journal_path(tmp_path):
    return tmp_path / "store.sqlite3.undo.jsonl"


def _manifest_path(tmp_path):
    return tmp_path / "store.sqlite3.import-manifest.json"


def _journal_entries(tmp_path):
    path = _journal_path(tmp_path)
    if not path.is_file():
        return []
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _write_export(tmp_path, name, records):
    path = tmp_path / name
    path.write_text(json.dumps(records), encoding="utf-8")
    return str(path)


def _three_records():
    return [
        {"id": "rec-1", "content": "First migrated memory: the wheel ships zero-dependency."},
        {"id": "rec-2", "content": "Second migrated memory: the version gate refuses loudly."},
        {"id": "rec-3", "content": "Third migrated memory: the undo journal carries payloads."},
    ]


def _migrate_argv(tmp_path, source):
    return ["migrate", "--from", source, "--store", str(_store_path(tmp_path))]


# --- the help text documents the recovery ------------------------------------


def test_migrate_help_documents_the_recovery(migrate_env):
    code, out, err = _run(["migrate", "--help"])
    assert code == 0
    assert "--resume" in out
    # The help names the recovery behavior: an interrupted migration is
    # completed or rolled back deterministically.
    assert "interrupted" in out.lower() or "recover" in out.lower()
    assert "resume" in out.lower()


# --- the default path is unchanged: no marker survives a completed run -------


def test_completed_migration_leaves_no_staging_marker(migrate_env, tmp_path):
    export = _write_export(tmp_path, "export.json", _three_records())
    code, out, err = _run(_migrate_argv(tmp_path, export))
    assert code == 0
    assert err == ""
    report = json.loads(out)
    assert report["command"] == "migrate"
    assert report["kept"] == 3
    # The marker's lifecycle ends with the run: it never survives completion.
    assert not _staging_path(tmp_path).exists()
    assert _manifest_path(tmp_path).is_file()
    store = LocalStore(str(_store_path(tmp_path)))
    assert len(store.observations()) == 3
    entries = _journal_entries(tmp_path)
    assert [entry["seq"] for entry in entries] == [1, 2, 3]


# --- interrupted before the commit: the re-run completes ---------------------


def test_interrupted_before_commit_rerun_completes(migrate_env, tmp_path, monkeypatch):
    export = _write_export(tmp_path, "export.json", _three_records())
    # The interruption is simulated by raising from inside the batched write:
    # the store never commits, while the marker and the journal entries are
    # already on disk -- exactly the window a crash leaves behind.
    with monkeypatch.context() as ctx:
        def crash(self, items):
            raise RuntimeError("simulated interruption before the store commit")

        ctx.setattr(LocalStore, "write_batch", crash)
        with pytest.raises(RuntimeError):
            _run(_migrate_argv(tmp_path, export))
    # The interruption left the marker, the journal entries, and an empty store.
    assert _staging_path(tmp_path).is_file()
    assert len(_journal_entries(tmp_path)) == 3
    store = LocalStore(str(_store_path(tmp_path)))
    assert len(store.observations()) == 0
    # The re-run of the same export completes: it rolls the interrupted run
    # back and migrates fresh -- the store fully migrated, the journal with
    # exactly the three entries (seq 1..3), the manifest written, no marker.
    code, out, err = _run(_migrate_argv(tmp_path, export))
    assert code == 0
    report = json.loads(out)
    assert report["command"] == "migrate"
    assert report["kept"] == 3
    store = LocalStore(str(_store_path(tmp_path)))
    assert len(store.observations()) == 3
    entries = _journal_entries(tmp_path)
    assert [entry["seq"] for entry in entries] == [1, 2, 3]
    assert [entry["key"] for entry in entries] == ["rec-1", "rec-2", "rec-3"]
    assert _manifest_path(tmp_path).is_file()
    assert not _staging_path(tmp_path).exists()


def test_resume_rolls_back_when_the_store_was_not_migrated(migrate_env, tmp_path, monkeypatch):
    export = _write_export(tmp_path, "export.json", _three_records())
    with monkeypatch.context() as ctx:
        def crash(self, items):
            raise RuntimeError("simulated interruption before the store commit")

        ctx.setattr(LocalStore, "write_batch", crash)
        with pytest.raises(RuntimeError):
            _run(_migrate_argv(tmp_path, export))
    # --resume rolls the interrupted run back: the journal returns to its
    # pre-migration state (empty), the store stays clean, the marker is gone.
    code, out, err = _run(["migrate", "--resume", "--store", str(_store_path(tmp_path))])
    assert code == 0
    assert err == ""
    report = json.loads(out)
    assert report["command"] == "migrate"
    assert report["action"] == "resume"
    assert report["resumed"] == "rolled_back"
    assert _journal_entries(tmp_path) == []
    store = LocalStore(str(_store_path(tmp_path)))
    assert len(store.observations()) == 0
    assert not _staging_path(tmp_path).exists()
    assert not _manifest_path(tmp_path).exists()


# --- interrupted after the commit: --resume completes ------------------------


def test_resume_completes_when_the_store_is_fully_migrated(migrate_env, tmp_path, monkeypatch):
    export = _write_export(tmp_path, "export.json", _three_records())
    with monkeypatch.context() as ctx:
        real = LocalStore.write_batch

        def crash(self, items):
            real(self, items)
            raise RuntimeError("simulated interruption after the store commit")

        ctx.setattr(LocalStore, "write_batch", crash)
        with pytest.raises(RuntimeError):
            _run(_migrate_argv(tmp_path, export))
    # The store is fully migrated and the journal holds the three entries,
    # but the run died before the manifest and the marker removal.
    store = LocalStore(str(_store_path(tmp_path)))
    assert len(store.observations()) == 3
    assert len(_journal_entries(tmp_path)) == 3
    assert _staging_path(tmp_path).is_file()
    assert not _manifest_path(tmp_path).is_file()
    journal_before = _journal_path(tmp_path).read_bytes()
    # --resume completes the interrupted run: the manifest is written from
    # the plan, the marker removed, the store and the journal untouched.
    code, out, err = _run(["migrate", "--resume", "--store", str(_store_path(tmp_path))])
    assert code == 0
    assert err == ""
    report = json.loads(out)
    assert report["command"] == "migrate"
    assert report["action"] == "resume"
    assert report["resumed"] == "completed"
    assert report["kept"] == 3
    assert _manifest_path(tmp_path).is_file()
    manifest = json.loads(_manifest_path(tmp_path).read_text(encoding="utf-8"))
    assert manifest["kept"] == 3
    assert manifest["records"] == ["rec-1", "rec-2", "rec-3"]
    assert not _staging_path(tmp_path).exists()
    assert _journal_path(tmp_path).read_bytes() == journal_before
    store = LocalStore(str(_store_path(tmp_path)))
    assert len(store.observations()) == 3


def test_rerun_of_the_same_export_completes_an_interrupted_run(migrate_env, tmp_path, monkeypatch):
    # A plain re-run of the same export (no --resume) recovers the interrupted
    # run: the store is already fully migrated, so the re-run completes it
    # (manifest written, marker removed) instead of writing a second time.
    export = _write_export(tmp_path, "export.json", _three_records())
    with monkeypatch.context() as ctx:
        real = LocalStore.write_batch

        def crash(self, items):
            real(self, items)
            raise RuntimeError("simulated interruption after the store commit")

        ctx.setattr(LocalStore, "write_batch", crash)
        with pytest.raises(RuntimeError):
            _run(_migrate_argv(tmp_path, export))
    code, out, err = _run(_migrate_argv(tmp_path, export))
    assert code == 0
    report = json.loads(out)
    assert report["action"] == "resume"
    assert report["resumed"] == "completed"
    assert _manifest_path(tmp_path).is_file()
    assert not _staging_path(tmp_path).exists()
    # The journal still holds exactly the interrupted run's three entries.
    assert [entry["seq"] for entry in _journal_entries(tmp_path)] == [1, 2, 3]


# --- the refusals: a pending marker guards the store -------------------------


def test_resume_without_a_marker_refuses(migrate_env, tmp_path):
    code, out, err = _run(["migrate", "--resume", "--store", str(_store_path(tmp_path))])
    assert code == 1
    assert out == ""
    assert "resume" in err.lower()
    assert "interrupted" in err.lower()


def test_rerun_with_a_different_export_refuses_while_a_marker_is_pending(
    migrate_env, tmp_path, monkeypatch
):
    export_a = _write_export(tmp_path, "a.json", _three_records())
    export_b = _write_export(
        tmp_path, "b.json",
        [{"id": "other-1", "content": "A different export entirely."}],
    )
    with monkeypatch.context() as ctx:
        def crash(self, items):
            raise RuntimeError("simulated interruption before the store commit")

        ctx.setattr(LocalStore, "write_batch", crash)
        with pytest.raises(RuntimeError):
            _run(_migrate_argv(tmp_path, export_a))
    journal_before = _journal_path(tmp_path).read_bytes()
    # Migrating a different export while the interrupted run is pending is a
    # loud refusal naming the remedy; nothing moves.
    code, out, err = _run(_migrate_argv(tmp_path, export_b))
    assert code == 1
    assert out == ""
    assert "--resume" in err
    assert _journal_path(tmp_path).read_bytes() == journal_before
    store = LocalStore(str(_store_path(tmp_path)))
    assert len(store.observations()) == 0


def test_resume_with_a_different_source_refuses(migrate_env, tmp_path, monkeypatch):
    export_a = _write_export(tmp_path, "a.json", _three_records())
    export_b = _write_export(
        tmp_path, "b.json",
        [{"id": "other-1", "content": "A different export entirely."}],
    )
    with monkeypatch.context() as ctx:
        def crash(self, items):
            raise RuntimeError("simulated interruption before the store commit")

        ctx.setattr(LocalStore, "write_batch", crash)
        with pytest.raises(RuntimeError):
            _run(_migrate_argv(tmp_path, export_a))
    code, out, err = _run(
        ["migrate", "--resume", "--from", export_b, "--store", str(_store_path(tmp_path))]
    )
    assert code == 1
    assert out == ""
    assert "--resume" in err or "source" in err.lower()
    # The marker survives the refusal.
    assert _staging_path(tmp_path).is_file()


def test_resume_refuses_when_the_journal_changed_outside_the_migration(
    migrate_env, tmp_path, monkeypatch
):
    # The interrupted run's journal tail was extended by another writer: the
    # rollback cannot verify the tail against the plan, so it refuses loudly
    # and leaves the store, the journal and the marker untouched.
    export = _write_export(tmp_path, "export.json", _three_records())
    with monkeypatch.context() as ctx:
        def crash(self, items):
            raise RuntimeError("simulated interruption before the store commit")

        ctx.setattr(LocalStore, "write_batch", crash)
        with pytest.raises(RuntimeError):
            _run(_migrate_argv(tmp_path, export))
    journal_before = _journal_path(tmp_path).read_bytes()
    with open(_journal_path(tmp_path), "a", encoding="utf-8") as handle:
        handle.write(
            json.dumps(
                {
                    "seq": 4,
                    "ts": "2026-01-02T00:00:00+00:00",
                    "kind": "remember",
                    "key": "external-key",
                    "before": None,
                    "after": {"id": "external-key", "content": "written by someone else"},
                },
                sort_keys=True,
                ensure_ascii=False,
            )
            + "\n"
        )
    code, out, err = _run(["migrate", "--resume", "--store", str(_store_path(tmp_path))])
    assert code == 1
    assert out == ""
    assert "journal" in err.lower()
    assert "manual review" in err.lower()
    # Nothing moved: the journal keeps the foreign line, the store is empty,
    # and the marker is still pending.
    assert _journal_path(tmp_path).read_bytes() != journal_before
    assert len(_journal_entries(tmp_path)) == 4
    store = LocalStore(str(_store_path(tmp_path)))
    assert len(store.observations()) == 0
    assert _staging_path(tmp_path).is_file()


# --- the usage surface --------------------------------------------------------


def test_missing_from_without_resume_is_still_a_usage_error(migrate_env, tmp_path):
    code, out, err = _run(["migrate", "--store", str(_store_path(tmp_path))])
    assert code == 2
    assert out == ""


# --- the verifier's durable probes (real coverage gaps it found) ---------------


def test_resume_rolls_back_a_partial_journal_remnant(migrate_env, tmp_path, monkeypatch):
    export = _write_export(tmp_path, "export.json", _three_records())
    with monkeypatch.context() as ctx:
        def crash(self, items):
            raise RuntimeError("simulated interruption")
        ctx.setattr(LocalStore, "write_batch", crash)
        with pytest.raises(RuntimeError):
            _run(_migrate_argv(tmp_path, export))
    data = _journal_path(tmp_path).read_bytes()
    lines = data.split(b"\n")
    _journal_path(tmp_path).write_bytes(lines[0] + b"\n" + lines[1][:40])  # crash mid-write
    code, out, err = _run(["migrate", "--resume", "--store", str(_store_path(tmp_path))])
    assert code == 0
    assert json.loads(out)["resumed"] == "rolled_back"
    assert _journal_entries(tmp_path) == []
    assert not _staging_path(tmp_path).exists()


def test_resume_refuses_a_corrupted_journal_tail(migrate_env, tmp_path, monkeypatch):
    export = _write_export(tmp_path, "export.json", _three_records())
    with monkeypatch.context() as ctx:
        def crash(self, items):
            raise RuntimeError("simulated interruption")
        ctx.setattr(LocalStore, "write_batch", crash)
        with pytest.raises(RuntimeError):
            _run(_migrate_argv(tmp_path, export))
    data = _journal_path(tmp_path).read_bytes()
    lines = data.split(b"\n")
    _journal_path(tmp_path).write_bytes(lines[0] + b"\n" + b"XXXX" + lines[1][4:])
    code, out, err = _run(["migrate", "--resume", "--store", str(_store_path(tmp_path))])
    assert code == 1
    assert "manual review" in err
    assert _staging_path(tmp_path).is_file()  # marker survives the refusal


def test_resume_refuses_a_journal_tail_that_is_not_utf8(migrate_env, tmp_path, monkeypatch):
    # Verifier advisory 1 (T11, S5): a SIGKILL landing inside a multi-byte
    # character of a journal line leaves a tail that cannot be decoded as
    # UTF-8. The rollback must produce the SAME documented manual-review
    # refusal as a corrupted non-prefix tail -- exit 1, a "manual review"
    # message naming the journal, the marker preserved, the journal bytes
    # untouched -- never an unhandled codec error.
    export = _write_export(tmp_path, "export.json", _three_records())
    with monkeypatch.context() as ctx:
        def crash(self, items):
            raise RuntimeError("simulated interruption")
        ctx.setattr(LocalStore, "write_batch", crash)
        with pytest.raises(RuntimeError):
            _run(_migrate_argv(tmp_path, export))
    data = _journal_path(tmp_path).read_bytes()
    lines = data.split(b"\n")
    # A valid line, then the first byte of a 3-byte UTF-8 sequence: the
    # crash landed mid-character, so the tail cannot be decoded as UTF-8.
    truncated = lines[0] + b"\n" + b"\xe2"
    _journal_path(tmp_path).write_bytes(truncated)
    code, out, err = _run(["migrate", "--resume", "--store", str(_store_path(tmp_path))])
    assert code == 1
    assert out == ""
    assert "manual review" in err
    # The refusal names the journal it cannot roll back.
    assert str(_journal_path(tmp_path)) in err
    # The marker survives the refusal and the journal bytes are untouched.
    assert _staging_path(tmp_path).is_file()
    assert _journal_path(tmp_path).read_bytes() == truncated