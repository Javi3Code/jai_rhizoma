"""``rhiz remember`` -- the validated agent-facing memory write (T1).

Spec: ``odd/tasks/p0-cli-integration.md`` T1 (S2, S3, S4). The write path
the external assessment identified as the main P0 gap: a validated memory
write with required type/provenance/scope, env-derived defaults, a secret
filter before write (S3) and a journal for reversibility (S2). These tests
pin the CLI wrapper's contract -- the exit codes, the secret-filter corpus,
the journal shape and the env defaults -- through ``main(argv)``; the store
itself keeps its own suite (``tests/test_local_store.py``).

Every test runs over a temporary store and a clean environment: no test
touches ``~/.engram``, the real settings chain or the network, and no test
sets a credential unless it names it.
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
from memory_stack import FUNCTIONAL_LEVELS  # noqa: E402

# The environment knobs this repository reads; every test starts with none of
# them set, so the host environment never decides what these tests resolve
# (the same discipline tests/test_jai_cli.py applies).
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

# The secret-looking corpus (S3): every one of these MUST be refused before
# anything is written. The benign corpus below MUST all be written.
SECRET_CORPUS = [
    "sk-proj-abc123def456ghi789jkl012mno345",
    "sk-ant-api03-abc123def456ghi789jkl012",
    "ghp_aBcDeFgHiJkLmNoPqRsTuVwXyZ0123456789",
    "github_pat_11ABCDEFG0abcdefghij_klmnopqrstuvwx",
    "AKIAIOSFODNN7EXAMPLE",
    "AIzaSyA1234567890abcdefghijklmnopqrstuvw",
    "ya29.a0AfH6SMCabc123def456ghi789jkl012mno",
    "xoxb-" + "0" * 12,  # built, not literal: the scanner must not see a token
    "glpat-aBcDeFgHiJkLmNoPqRsT",
    "hf_aBcDeFgHiJkLmNoPqRsTuVwXyZ",
    "npm_aBcDeFgHiJkLmNoPqRsTuVwXyZ01234",
    "pypi-AgEIcHlwaS5vcmcAaBbCcDdEeFf",
    "sk_live_" + "0" * 24,  # built, not literal: the scanner must not see a key
    "SG.aBcDeFgHiJkLmNoPqRs.TuVwXyZ0123456789abc",
    "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjM0NTY3ODkwIn0.dozjgNryP4J3jVmNHl0w5N",
    "-----BEGIN OPENSSH PRIVATE KEY-----\nb3BlbnNzaC1rZXktdjEA\n",
    "-----BEGIN RSA PRIVATE KEY-----\nMIIEow\n",
    "password=hunter2secretvalue",
    "api_key: abcdef123456789",
    "token = \"s3cr3t-value-here\"",
    "client_secret: aaaa1111bbbb2222",
    "https://deploy:Sup3rSecretPass@example.com/repo.git",
]

BENIGN_CORPUS = [
    "The deployment guide explains how to ship the zero-dependency wheel.",
    "Meeting notes: the scaling bench measures retrieval latency at size.",
    "The token budget for the context builder is 4096 tokens per request.",
    "Set the API key in the environment, never in a settings file.",
    "The password policy requires a long passphrase.",
    "https://127.0.0.1:8082/v1 is the loopback embeddings endpoint.",
    "The git remote is git@github.com:javi3code/jai_rizhoma.git",
    "commit 2b56b37 pinned the packaging contract in pyproject.toml",
    "The secret sauce is a zero-dependency wheel over the shipped modules.",
    "rhiz doctor reports whether the local store is readable.",
]


@pytest.fixture
def remember_env(tmp_path, monkeypatch):
    """A clean environment over a temporary store directory.

    HOME points at a temporary directory, so the global settings chain (which
    the CLI reads for the standalone keys) finds nothing and the real user
    config never decides what these tests resolve.
    """
    for key in CLEAN_ENV_KEYS:
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("HOME", str(tmp_path / "remember-home"))
    monkeypatch.setenv("NAN_MEMORY_GRAPH_PATH", "off")
    monkeypatch.setenv("JAI_CTX_SIDECAR_PATH", str(tmp_path / "provenance.json"))
    store = tmp_path / "store.sqlite3"
    monkeypatch.setenv("RHIZOMA_LOCAL_STORE_PATH", str(store))
    return tmp_path


def _run(argv, env=None):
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


def _journal_entries(tmp_path):
    path = _journal_path(tmp_path)
    if not path.is_file():
        return []
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _remember_argv(tmp_path, content, *extra):
    return [
        "remember", "--store", str(_store_path(tmp_path)),
        "--type", "episodic", "--content", content, *extra,
    ]


# --- usage and the required fields ------------------------------------------


def test_remember_help_documents_the_command(remember_env):
    code, out, err = _run(["--help"])
    assert code == 0
    assert "remember" in out


def test_remember_requires_type(remember_env, tmp_path):
    code, out, err = _run(
        ["remember", "--store", str(_store_path(tmp_path)),
         "--content", "a memory about deployment"]
    )
    assert code == 2
    assert out == ""
    assert err != ""
    assert not _store_path(tmp_path).exists()


def test_remember_requires_content(remember_env, tmp_path):
    code, out, err = _run(
        ["remember", "--store", str(_store_path(tmp_path)), "--type", "episodic"]
    )
    assert code == 2
    assert out == ""
    assert not _store_path(tmp_path).exists()


def test_remember_refuses_positional_and_content_flag_together(remember_env, tmp_path):
    code, out, err = _run(
        ["remember", "--store", str(_store_path(tmp_path)),
         "--type", "episodic", "--content", "flag content", "positional content"]
    )
    assert code == 2
    assert out == ""
    assert not _store_path(tmp_path).exists()


def test_remember_requires_a_store(remember_env, tmp_path, monkeypatch):
    monkeypatch.delenv("RHIZOMA_LOCAL_STORE_PATH", raising=False)
    code, out, err = _run(
        ["remember", "--type", "episodic", "--content", "a memory"]
    )
    assert code == 2
    assert out == ""
    assert "localStorePath" in err or "RHIZOMA_LOCAL_STORE_PATH" in err


# --- the happy write path ----------------------------------------------------


def test_remember_writes_through_the_local_store(remember_env, tmp_path):
    code, out, err = _run(_remember_argv(tmp_path, "the product ships as a zero-dependency wheel"))
    assert code == 0
    assert err == ""
    report = json.loads(out)
    assert report["command"] == "remember"
    assert report["written"] == 1
    assert report["created"] is True
    assert report["type"] == "episodic"
    assert report["store"] == str(_store_path(tmp_path))
    assert report["id"].startswith("mem-")

    store = LocalStore(str(_store_path(tmp_path)))
    rows = store.read(report["id"])
    assert len(rows) == 1
    row = rows[0]
    assert row.content == "the product ships as a zero-dependency wheel"
    assert row.source == report["provenance"]
    metadata = store.metadata(report["id"])
    assert metadata is not None
    assert metadata["type"] == "episodic"
    assert isinstance(metadata["scope"], dict)


def test_remember_accepts_content_from_the_positional_argument(remember_env, tmp_path):
    code, out, err = _run(
        ["remember", "--store", str(_store_path(tmp_path)),
         "--type", "episodic", "positional memory body"]
    )
    assert code == 0
    report = json.loads(out)
    store = LocalStore(str(_store_path(tmp_path)))
    assert store.read(report["id"])[0].content == "positional memory body"


def test_remember_accepts_content_from_stdin(remember_env, tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "stdin", io.StringIO("piped memory body\n"))
    code, out, err = _run(
        ["remember", "--store", str(_store_path(tmp_path)), "--type", "episodic"]
    )
    assert code == 0
    report = json.loads(out)
    store = LocalStore(str(_store_path(tmp_path)))
    assert store.read(report["id"])[0].content == "piped memory body\n"


def test_remember_accepts_an_explicit_id(remember_env, tmp_path):
    code, out, err = _run(
        _remember_argv(tmp_path, "a memory with a chosen id", "--id", "mem-chosen")
    )
    assert code == 0
    assert json.loads(out)["id"] == "mem-chosen"
    store = LocalStore(str(_store_path(tmp_path)))
    assert len(store.read("mem-chosen")) == 1


def test_remember_works_offline_with_no_api_key(remember_env, tmp_path):
    # The fixture clears NAN_API_KEY and the whole provider chain: the write
    # needs no key and no network (the keyword fallback discipline).
    assert "NAN_API_KEY" not in os.environ
    code, out, err = _run(_remember_argv(tmp_path, "an offline memory"))
    assert code == 0
    assert json.loads(out)["written"] == 1


# --- type validation ----------------------------------------------------------


def test_remember_refuses_an_unknown_type(remember_env, tmp_path):
    code, out, err = _run(
        _remember_argv(tmp_path, "a memory", "--type", "bogus-type")
    )
    assert code == 1
    assert out == ""
    assert "bogus-type" in err
    for memory_type in FUNCTIONAL_LEVELS:
        assert memory_type in err
    # Fail closed: nothing was written, not even the store file.
    assert not _store_path(tmp_path).exists()
    assert not _journal_path(tmp_path).exists()


def test_remember_accepts_every_shipped_memory_type(remember_env, tmp_path):
    for index, memory_type in enumerate(FUNCTIONAL_LEVELS):
        code, out, err = _run(
            _remember_argv(tmp_path, f"a {memory_type} memory",
                           "--type", memory_type, "--id", f"mem-type-{index}")
        )
        assert code == 0, (memory_type, err)
    store = LocalStore(str(_store_path(tmp_path)))
    for index, memory_type in enumerate(FUNCTIONAL_LEVELS):
        metadata = store.metadata(f"mem-type-{index}")
        assert metadata["type"] == memory_type


# --- the secret filter (S3) ---------------------------------------------------


@pytest.mark.parametrize("secret", SECRET_CORPUS)
def test_remember_refuses_the_secret_corpus(remember_env, tmp_path, secret):
    code, out, err = _run(_remember_argv(tmp_path, secret))
    assert code == 1
    assert out == ""
    assert "secret" in err.lower()
    # Fail closed: no store row, no journal entry, no store file.
    assert not _store_path(tmp_path).exists()
    assert not _journal_path(tmp_path).exists()


@pytest.mark.parametrize("benign", BENIGN_CORPUS)
def test_remember_writes_the_benign_corpus(remember_env, tmp_path, benign):
    code, out, err = _run(_remember_argv(tmp_path, benign))
    assert code == 0, err
    report = json.loads(out)
    store = LocalStore(str(_store_path(tmp_path)))
    assert store.read(report["id"])[0].content == benign


def test_remember_secret_refusal_never_echoes_the_secret(remember_env, tmp_path):
    secret = "password=hunter2secretvalue"
    code, out, err = _run(_remember_argv(tmp_path, secret))
    assert code == 1
    assert secret not in err
    assert secret not in out
    # Not even a fragment of the value rides back on the streams.
    assert "hunter2secretvalue" not in err
    assert "hunter2secretvalue" not in out


def test_remember_scans_provenance_for_secrets_too(remember_env, tmp_path):
    code, out, err = _run(
        _remember_argv(tmp_path, "a benign memory", "--provenance", "password=hunter2secretvalue")
    )
    assert code == 1
    assert out == ""
    assert not _store_path(tmp_path).exists()


# --- scope validation ---------------------------------------------------------


def test_remember_refuses_a_non_object_scope(remember_env, tmp_path):
    code, out, err = _run(
        _remember_argv(tmp_path, "a memory", "--scope", "[1, 2]")
    )
    assert code == 1
    assert out == ""
    assert not _store_path(tmp_path).exists()


def test_remember_refuses_an_unknown_scope_kind(remember_env, tmp_path):
    code, out, err = _run(
        _remember_argv(tmp_path, "a memory", "--scope", '{"kind": "bogus"}')
    )
    assert code == 1
    assert out == ""
    assert "bogus" in err
    assert not _store_path(tmp_path).exists()


def test_remember_stores_the_scope_as_given(remember_env, tmp_path):
    scope = {"kind": "project", "project": "jai_rizhoma", "visibility": "private"}
    code, out, err = _run(
        _remember_argv(tmp_path, "a scoped memory", "--scope", json.dumps(scope))
    )
    assert code == 0
    report = json.loads(out)
    assert report["scope"] == scope
    assert report["scope_source"] == "flag"
    store = LocalStore(str(_store_path(tmp_path)))
    assert store.metadata(report["id"])["scope"] == scope


# --- env-derived defaults (S4) ------------------------------------------------


def test_remember_derives_provenance_and_scope_from_the_environment(
    remember_env, tmp_path, monkeypatch
):
    monkeypatch.setenv("RHIZOMA_WORKSPACE", str(tmp_path / "proj-x"))
    code, out, err = _run(
        ["remember", "--store", str(_store_path(tmp_path)),
         "--type", "episodic", "--content", "a memory with derived defaults"]
    )
    assert code == 0, err
    report = json.loads(out)
    assert report["provenance_source"] == "env"
    assert report["scope_source"] == "env"
    assert report["provenance"] == "rhiz-cli:proj-x"
    assert report["scope"] == {"project": "proj-x"}


def test_remember_derives_the_project_from_the_working_directory(
    remember_env, tmp_path, monkeypatch
):
    # No RHIZOMA_WORKSPACE: the working directory names the project.
    monkeypatch.chdir(tmp_path)
    code, out, err = _run(
        ["remember", "--store", str(_store_path(tmp_path)),
         "--type", "episodic", "--content", "a memory in a bare directory"]
    )
    assert code == 0, err
    report = json.loads(out)
    assert report["scope_source"] == "env"
    assert report["scope"]["project"] == tmp_path.name


def test_remember_flag_defaults_win_over_the_environment(remember_env, tmp_path, monkeypatch):
    monkeypatch.setenv("RHIZOMA_WORKSPACE", str(tmp_path / "proj-x"))
    code, out, err = _run(
        _remember_argv(
            tmp_path, "a memory with explicit fields",
            "--provenance", "agent-session-42",
            "--scope", '{"project": "explicit"}',
        )
    )
    assert code == 0, err
    report = json.loads(out)
    assert report["provenance"] == "agent-session-42"
    assert report["provenance_source"] == "flag"
    assert report["scope"] == {"project": "explicit"}
    assert report["scope_source"] == "flag"


# --- the journal (S2, reversibility) ------------------------------------------


def test_remember_journals_a_new_write_with_the_inverse_payload(remember_env, tmp_path):
    code, out, err = _run(_remember_argv(tmp_path, "the first memory", "--id", "mem-j1"))
    assert code == 0
    report = json.loads(out)
    entries = _journal_entries(tmp_path)
    assert len(entries) == 1
    entry = entries[0]
    assert entry["seq"] == 1
    assert entry["kind"] == "remember"
    assert entry["key"] == "mem-j1"
    # A new key: the inverse payload records that there was no prior row.
    assert entry["before"] is None
    assert entry["after"]["id"] == "mem-j1"
    assert entry["after"]["content"] == "the first memory"
    assert entry["after"]["type"] == "episodic"
    assert report["journal"] == str(_journal_path(tmp_path))
    assert report["journal_seq"] == 1


def test_remember_journals_an_update_with_the_prior_row(remember_env, tmp_path):
    code, out, err = _run(_remember_argv(tmp_path, "the first version", "--id", "mem-j2"))
    assert code == 0
    code, out, err = _run(
        _remember_argv(tmp_path, "the corrected version", "--id", "mem-j2")
    )
    assert code == 0
    report = json.loads(out)
    # The key existed: the write is an update, and the journal carries the
    # full prior row so the inverse is a write of ``before``.
    assert report["created"] is False
    entries = _journal_entries(tmp_path)
    assert len(entries) == 2
    second = entries[1]
    assert second["seq"] == 2
    assert second["key"] == "mem-j2"
    assert second["before"] is not None
    assert second["before"]["content"] == "the first version"
    assert second["after"]["content"] == "the corrected version"
    # The inverse of the update is executable with the store's own write:
    # writing ``before`` back restores the prior row exactly.
    store = LocalStore(str(_store_path(tmp_path)))
    store.write([second["before"]])
    assert store.read("mem-j2")[0].content == "the first version"


def test_remember_journal_is_append_only_jsonl(remember_env, tmp_path):
    for index in range(3):
        code, out, err = _run(
            _remember_argv(tmp_path, f"memory number {index}", "--id", f"mem-j3-{index}")
        )
        assert code == 0
    entries = _journal_entries(tmp_path)
    assert [entry["seq"] for entry in entries] == [1, 2, 3]
    assert [entry["key"] for entry in entries] == [
        "mem-j3-0", "mem-j3-1", "mem-j3-2",
    ]


def test_remember_refusal_writes_no_journal_entry(remember_env, tmp_path):
    code, out, err = _run(_remember_argv(tmp_path, SECRET_CORPUS[0]))
    assert code == 1
    assert not _journal_path(tmp_path).exists()


# --- the credential discipline ------------------------------------------------


def test_remember_never_prints_a_credential(remember_env, tmp_path, monkeypatch):
    monkeypatch.setenv("NAN_API_KEY", "sk-live-should-never-appear-0000")
    code, out, err = _run(_remember_argv(tmp_path, "a memory about deployment"))
    assert code == 0
    assert "sk-live-should-never-appear-0000" not in out
    assert "sk-live-should-never-appear-0000" not in err


# --- remember --undo (T6, S3): the reversible write ---------------------------
#
# The undo surface replays the inverse of the most recent journaled remember:
# an update-inverse is a write of the journaled prior row, a create-inverse is
# a per-key LocalStore.delete (T5). The undo is itself journaled, so undoing
# an undo restores the pre-undo state. The empty journal is an honest no-op
# (exit 0, ``undone: false``), and --undo is mutually exclusive with every
# write argument (exit 2).


def _undo_argv(tmp_path, *extra):
    return ["remember", "--store", str(_store_path(tmp_path)), "--undo", *extra]


def test_remember_undo_help_documents_the_flag(remember_env):
    code, out, err = _run(["remember", "--help"])
    assert code == 0
    assert "--undo" in out


def test_remember_undo_of_a_create_deletes_the_key(remember_env, tmp_path):
    code, out, err = _run(
        _remember_argv(tmp_path, "a memory that will be undone", "--id", "mem-u1")
    )
    assert code == 0
    code, out, err = _run(_undo_argv(tmp_path))
    assert code == 0
    assert err == ""
    report = json.loads(out)
    assert report["command"] == "remember"
    assert report["action"] == "undo"
    assert report["undone"] is True
    assert report["key"] == "mem-u1"
    assert report["inverse"] == "delete"
    assert report["removed"] == 1
    assert report["present_after"] is False
    assert report["journal_seq"] == 2
    # The key is gone through the store's own per-key delete.
    store = LocalStore(str(_store_path(tmp_path)))
    assert store.read("mem-u1") == ()
    # The undo itself is journaled with the inverse payload: the same line
    # shape, before = the state the undo replaced, after = the state it left.
    entries = _journal_entries(tmp_path)
    assert len(entries) == 2
    undo_entry = entries[1]
    assert undo_entry["seq"] == 2
    assert undo_entry["kind"] == "remember-undo"
    assert undo_entry["key"] == "mem-u1"
    assert undo_entry["before"] == entries[0]["after"]
    assert undo_entry["after"] is None


def test_remember_undo_of_an_update_writes_the_prior_row_back(remember_env, tmp_path):
    code, out, err = _run(_remember_argv(tmp_path, "the first version", "--id", "mem-u2"))
    assert code == 0
    code, out, err = _run(_remember_argv(tmp_path, "the corrected version", "--id", "mem-u2"))
    assert code == 0
    code, out, err = _run(_undo_argv(tmp_path))
    assert code == 0
    report = json.loads(out)
    assert report["undone"] is True
    assert report["key"] == "mem-u2"
    assert report["inverse"] == "write-back"
    assert report["written"] == 1
    assert report["present_after"] is True
    store = LocalStore(str(_store_path(tmp_path)))
    assert store.read("mem-u2")[0].content == "the first version"
    entries = _journal_entries(tmp_path)
    assert len(entries) == 3
    undo_entry = entries[2]
    assert undo_entry["kind"] == "remember-undo"
    assert undo_entry["before"]["content"] == "the corrected version"
    assert undo_entry["after"]["content"] == "the first version"


def test_remember_undo_is_itself_reversible_for_a_create(remember_env, tmp_path):
    # remember (new key) -> undo (delete) -> undo (write back): the store
    # returns to the state before the first undo.
    code, out, err = _run(_remember_argv(tmp_path, "the original memory", "--id", "mem-u3"))
    assert code == 0
    code, out, err = _run(_undo_argv(tmp_path))
    assert code == 0
    assert json.loads(out)["inverse"] == "delete"
    store = LocalStore(str(_store_path(tmp_path)))
    assert store.read("mem-u3") == ()
    code, out, err = _run(_undo_argv(tmp_path))
    assert code == 0
    report = json.loads(out)
    assert report["undone"] is True
    assert report["key"] == "mem-u3"
    assert report["inverse"] == "write-back"
    assert report["present_after"] is True
    assert store.read("mem-u3")[0].content == "the original memory"


def test_remember_undo_is_itself_reversible_for_an_update(remember_env, tmp_path):
    # remember v1 -> remember v2 -> undo (v1) -> undo (v2): the store returns
    # to the state before the first undo.
    code, out, err = _run(_remember_argv(tmp_path, "version one", "--id", "mem-u4"))
    assert code == 0
    code, out, err = _run(_remember_argv(tmp_path, "version two", "--id", "mem-u4"))
    assert code == 0
    code, out, err = _run(_undo_argv(tmp_path))
    assert code == 0
    assert json.loads(out)["inverse"] == "write-back"
    store = LocalStore(str(_store_path(tmp_path)))
    assert store.read("mem-u4")[0].content == "version one"
    code, out, err = _run(_undo_argv(tmp_path))
    assert code == 0
    report = json.loads(out)
    assert report["undone"] is True
    assert report["inverse"] == "write-back"
    assert store.read("mem-u4")[0].content == "version two"


def test_remember_undo_takes_the_most_recent_entry(remember_env, tmp_path):
    code, out, err = _run(_remember_argv(tmp_path, "the first key", "--id", "mem-u5a"))
    assert code == 0
    code, out, err = _run(_remember_argv(tmp_path, "the second key", "--id", "mem-u5b"))
    assert code == 0
    code, out, err = _run(_undo_argv(tmp_path))
    assert code == 0
    report = json.loads(out)
    # The most recent journaled write is the one undone, not the oldest.
    assert report["key"] == "mem-u5b"
    store = LocalStore(str(_store_path(tmp_path)))
    assert store.read("mem-u5b") == ()
    assert len(store.read("mem-u5a")) == 1


def test_remember_undo_with_an_empty_journal_is_an_honest_noop(remember_env, tmp_path):
    # The empty-journal contract (pinned here): exit 0, an explicit
    # "nothing to undo" report, and nothing created -- no store, no journal.
    code, out, err = _run(_undo_argv(tmp_path))
    assert code == 0
    assert err == ""
    report = json.loads(out)
    assert report["command"] == "remember"
    assert report["action"] == "undo"
    assert report["undone"] is False
    assert report["reason"] == "nothing to undo"
    assert not _store_path(tmp_path).exists()
    assert not _journal_path(tmp_path).exists()


def test_remember_undo_after_a_refused_write_has_nothing_to_undo(remember_env, tmp_path):
    # A refused write leaves no journal entry, so there is nothing to undo.
    code, out, err = _run(_remember_argv(tmp_path, SECRET_CORPUS[0]))
    assert code == 1
    code, out, err = _run(_undo_argv(tmp_path))
    assert code == 0
    assert json.loads(out)["undone"] is False


@pytest.mark.parametrize(
    "extra, expected",
    [
        (["--type", "episodic"], "--type"),
        (["--provenance", "agent-session"], "--provenance"),
        (['--scope', '{"project": "x"}'], "--scope"),
        (["--content", "some content"], "--content"),
        (["--id", "mem-x"], "--id"),
        (["positional body"], "positional"),
    ],
)
def test_remember_undo_refuses_write_args(remember_env, tmp_path, extra, expected):
    # --undo is mutually exclusive with every write argument: a usage refusal
    # (exit 2) naming the refused argument, and nothing is written or journaled.
    code, out, err = _run(_undo_argv(tmp_path, *extra))
    assert code == 2
    assert out == ""
    assert expected in err
    assert not _journal_path(tmp_path).exists()


def test_remember_undo_report_never_echoes_the_content(remember_env, tmp_path):
    content = "a memory whose content must never ride back on the streams"
    code, out, err = _run(_remember_argv(tmp_path, content, "--id", "mem-u6"))
    assert code == 0
    code, out, err = _run(_undo_argv(tmp_path))
    assert code == 0
    assert content not in out
    assert content not in err
    # Not even a fragment of the content rides back on the streams.
    assert "must never ride back" not in out
    assert "must never ride back" not in err


def test_remember_undo_requires_a_store(remember_env, tmp_path, monkeypatch):
    monkeypatch.delenv("RHIZOMA_LOCAL_STORE_PATH", raising=False)
    code, out, err = _run(["remember", "--undo"])
    assert code == 2
    assert out == ""
    assert "localStorePath" in err or "RHIZOMA_LOCAL_STORE_PATH" in err


def test_remember_undo_reports_a_missing_key_honestly(remember_env, tmp_path):
    # Journal/store drift: the journal says the key was created, but the key
    # is already absent (deleted behind the journal's back). The create-inverse
    # is a reported no-op (removed: 0), never a crash.
    rhizoma_cli._remember_journal_append(
        _journal_path(tmp_path),
        {
            "ts": "2026-01-01T00:00:00+00:00",
            "kind": "remember",
            "key": "mem-drift",
            "before": None,
            "after": {"id": "mem-drift", "content": "a journaled record"},
        },
    )
    code, out, err = _run(_undo_argv(tmp_path))
    assert code == 0
    report = json.loads(out)
    assert report["undone"] is True
    assert report["inverse"] == "delete"
    assert report["removed"] == 0
    assert report["present_after"] is False


def test_remember_undo_refuses_a_corrupt_journal_line(remember_env, tmp_path):
    # A corrupt journal line is a loud runtime error (exit 1) that never
    # echoes the line content.
    _journal_path(tmp_path).write_text(
        '{"seq": 1, "ts": "t", "kind": "remember", "key": "k", '
        '"before": null, "after": null}\nnot json at all\n',
        encoding="utf-8",
    )
    code, out, err = _run(_undo_argv(tmp_path))
    assert code == 1
    assert out == ""
    assert "not json at all" not in err