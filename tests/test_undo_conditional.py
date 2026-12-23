"""``rhiz remember --undo`` -- the conditional undo guard (consolidation T4a, S4).

Spec: ``odd/tasks/consolidation-guarantees.md`` T4 (S4): before the undo
applies the inverse of the most recent journaled entry, the CURRENT stored
state of the affected key is compared against the state that entry's write
produced (the expected post-state, the entry's ``after``). A key updated,
deleted or otherwise changed behind the journal's back refuses the undo --
a clear error, a non-zero exit code, and the store and the journal left
unchanged. A matching state (or a create-inverse whose key is still absent,
the documented no-op) applies the undo as today, and the undo stays
reversible (the undo itself is journaled).

These tests pin the guard through ``main(argv)``: the exit codes, the exact
refusal surface (the key named, the drift kind, the unchanged promise --
never memory content), and that a refused undo leaves the stored rows and
the journal byte-identical. Every test runs over a temporary store and a
clean environment: no test touches ``~/.engram``, the real settings chain
or the network.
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
# (tests/_offline_env.py), plus the CLI knobs tests/test_remember.py scrubs:
# every test starts with none of them set, so the host environment never
# decides what these tests resolve.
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
def undo_env(tmp_path, monkeypatch):
    """A clean environment over a temporary store directory."""
    for key in CLEAN_ENV_KEYS + OFFLINE_RETRIEVER_ENV:
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("HOME", str(tmp_path / "undo-home"))
    monkeypatch.setenv("NAN_MEMORY_GRAPH_PATH", "off")
    monkeypatch.setenv("JAI_CTX_SIDECAR_PATH", str(tmp_path / "provenance.json"))
    monkeypatch.setenv("RHIZOMA_LOCAL_STORE_PATH", str(tmp_path / "store.sqlite3"))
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


def _journal_path(tmp_path):
    return tmp_path / "store.sqlite3.undo.jsonl"


def _journal_bytes(tmp_path):
    path = _journal_path(tmp_path)
    return path.read_bytes() if path.is_file() else None


def _remember(tmp_path, content, record_id):
    return _run(
        [
            "remember", "--store", str(_store_path(tmp_path)),
            "--type", "episodic", "--content", content, "--id", record_id,
        ]
    )


def _undo(tmp_path):
    return _run(["remember", "--store", str(_store_path(tmp_path)), "--undo"])


def _write_behind_the_journal(tmp_path, record_id, content):
    """A write that bypasses the journal -- the drift the guard must catch."""
    store = LocalStore(str(_store_path(tmp_path)))
    store.write([{"id": record_id, "content": content, "source": "external"}])


# --- the no-drift undos apply, exactly as before the guard ------------------


def test_undo_applies_for_a_create_when_no_drift(undo_env, tmp_path):
    # The create-inverse with the key still present and exactly as journaled:
    # the undo deletes it, exit 0, and the undo is journaled.
    code, out, err = _remember(tmp_path, "a memory that will be undone", "mem-nc1")
    assert code == 0
    code, out, err = _undo(tmp_path)
    assert code == 0
    assert err == ""
    report = json.loads(out)
    assert report["undone"] is True
    assert report["inverse"] == "delete"
    assert report["removed"] == 1
    assert report["present_after"] is False
    store = LocalStore(str(_store_path(tmp_path)))
    assert store.read("mem-nc1") == ()
    entries = [
        json.loads(line)
        for line in _journal_path(tmp_path).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(entries) == 2
    assert entries[1]["kind"] == "remember-undo"


def test_undo_applies_for_an_update_when_no_drift(undo_env, tmp_path):
    # The update-inverse with the key still exactly as the journaled write
    # left it: the undo writes the prior row back, exit 0.
    code, out, err = _remember(tmp_path, "version one", "mem-nc2")
    assert code == 0
    code, out, err = _remember(tmp_path, "version two", "mem-nc2")
    assert code == 0
    code, out, err = _undo(tmp_path)
    assert code == 0
    report = json.loads(out)
    assert report["undone"] is True
    assert report["inverse"] == "write-back"
    assert report["present_after"] is True
    store = LocalStore(str(_store_path(tmp_path)))
    assert store.read("mem-nc2")[0].content == "version one"


# --- the drift refusals: exit 1, the key named, store and journal unchanged --


def test_undo_refuses_update_drift(undo_env, tmp_path):
    # The key was rewritten behind the journal's back: the undo refuses with
    # a clear error (exit 1), the store keeps the external rewrite, and the
    # journal is byte-identical -- no undo entry is appended.
    code, out, err = _remember(tmp_path, "version one", "mem-nc3")
    assert code == 0
    code, out, err = _remember(tmp_path, "version two", "mem-nc3")
    assert code == 0
    _write_behind_the_journal(tmp_path, "mem-nc3", "an external rewrite")
    journal_before = _journal_bytes(tmp_path)
    code, out, err = _undo(tmp_path)
    assert code == 1
    assert out == ""
    assert "mem-nc3" in err
    assert "behind the journal" in err
    assert "unchanged" in err
    # The external rewrite survives; the journal did not move.
    store = LocalStore(str(_store_path(tmp_path)))
    assert store.read("mem-nc3")[0].content == "an external rewrite"
    assert _journal_bytes(tmp_path) == journal_before


def test_undo_refuses_delete_drift(undo_env, tmp_path):
    # The key was deleted behind the journal's back: the undo refuses (exit
    # 1), the key stays absent, and the journal is byte-identical.
    code, out, err = _remember(tmp_path, "version one", "mem-nc4")
    assert code == 0
    code, out, err = _remember(tmp_path, "version two", "mem-nc4")
    assert code == 0
    LocalStore(str(_store_path(tmp_path))).delete("mem-nc4")
    journal_before = _journal_bytes(tmp_path)
    code, out, err = _undo(tmp_path)
    assert code == 1
    assert out == ""
    assert "mem-nc4" in err
    assert "deleted" in err
    assert "unchanged" in err
    store = LocalStore(str(_store_path(tmp_path)))
    assert store.read("mem-nc4") == ()
    assert _journal_bytes(tmp_path) == journal_before


def test_undo_refuses_create_inverse_when_the_key_changed(undo_env, tmp_path):
    # The journaled write created the key, but the key now holds different
    # content: it was changed behind the journal's back, so the delete
    # inverse refuses (exit 1) and nothing moves.
    code, out, err = _remember(tmp_path, "the original memory", "mem-nc5")
    assert code == 0
    _write_behind_the_journal(tmp_path, "mem-nc5", "an external rewrite")
    journal_before = _journal_bytes(tmp_path)
    code, out, err = _undo(tmp_path)
    assert code == 1
    assert out == ""
    assert "mem-nc5" in err
    assert "behind the journal" in err
    assert "unchanged" in err
    store = LocalStore(str(_store_path(tmp_path)))
    assert store.read("mem-nc5")[0].content == "an external rewrite"
    assert _journal_bytes(tmp_path) == journal_before


def test_undo_refuses_when_the_key_was_recreated_behind_the_journal(undo_env, tmp_path):
    # create -> undo (delete, journaled) -> the key is recreated behind the
    # journal's back. The most recent entry's inverse is a create (write the
    # record back) whose expected post-state is an absent key; the key is
    # present, so the undo refuses (exit 1) and nothing moves.
    code, out, err = _remember(tmp_path, "the original memory", "mem-nc6")
    assert code == 0
    code, out, err = _undo(tmp_path)
    assert code == 0
    assert json.loads(out)["inverse"] == "delete"
    _write_behind_the_journal(tmp_path, "mem-nc6", "a recreated memory")
    journal_before = _journal_bytes(tmp_path)
    code, out, err = _undo(tmp_path)
    assert code == 1
    assert out == ""
    assert "mem-nc6" in err
    assert "recreated" in err
    assert "unchanged" in err
    store = LocalStore(str(_store_path(tmp_path)))
    assert store.read("mem-nc6")[0].content == "a recreated memory"
    assert _journal_bytes(tmp_path) == journal_before


def test_undo_refusal_never_echoes_the_content(undo_env, tmp_path):
    # The refusal names the key and the drift kind only -- never a fragment
    # of the stored or journaled content.
    secret_content = "the drift victim content that must never ride back"
    code, out, err = _remember(tmp_path, secret_content, "mem-nc7")
    assert code == 0
    _write_behind_the_journal(tmp_path, "mem-nc7", "an external rewrite")
    code, out, err = _undo(tmp_path)
    assert code == 1
    assert secret_content not in err
    assert "drift victim" not in err
    assert "external rewrite" not in err


# --- the documented exception: a create-inverse whose key is still absent ----


def test_undo_of_a_create_inverse_with_an_absent_key_is_a_noop(undo_env, tmp_path):
    # The documented exception (the journal-first failure mode): the journaled
    # write's store write never landed, so the key is still absent. The
    # create-inverse applies as today -- a reported no-op (removed: 0), exit 0.
    rhizoma_cli._remember_journal_append(
        _journal_path(tmp_path),
        {
            "ts": "2026-01-01T00:00:00+00:00",
            "kind": "remember",
            "key": "mem-nc8",
            "before": None,
            "after": {"id": "mem-nc8", "content": "a journaled record"},
        },
    )
    code, out, err = _undo(tmp_path)
    assert code == 0
    assert err == ""
    report = json.loads(out)
    assert report["undone"] is True
    assert report["inverse"] == "delete"
    assert report["removed"] == 0
    assert report["present_after"] is False


# --- the help text documents the guard ---------------------------------------


def test_remember_help_documents_the_conditional_undo(undo_env):
    code, out, err = _run(["remember", "--help"])
    assert code == 0
    assert "--undo" in out
    # The help names the drift refusal: the undo compares the expected state
    # and refuses when the key changed behind the journal's back.
    assert "drift" in out.lower()
    assert "behind the journal" in out


# --- the verifier's durable probe (a real coverage gap it found) ---------------


def test_undo_refuses_metadata_drift(undo_env, tmp_path):
    code, _, _ = _remember(tmp_path, "a memory with metadata", "mem-nc9")
    assert code == 0
    store = LocalStore(str(_store_path(tmp_path)))
    store.write([{"id": "mem-nc9", "content": "a memory with metadata",
                  "source": "rhiz-cli:test", "tags": [], "type": "episodic",
                  "scope": {"project": "test"}, "extra": "changed behind the journal"}])
    journal_before = _journal_bytes(tmp_path)
    code, out, err = _undo(tmp_path)
    assert code == 1
    assert "mem-nc9" in err and "unchanged" in err
    assert _journal_bytes(tmp_path) == journal_before