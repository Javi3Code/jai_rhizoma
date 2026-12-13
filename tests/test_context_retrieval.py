"""JAI Context Retrieval: the facade over SmartRetrieval, and its two modes.

Spec: `odd/tasks/jai-context-retrieval.md`, T3 (S0, S2, S5).

The two modes are the whole point of this file:

* **`read`** is today's behaviour, byte for byte. The facade delegates, adds no
  result key, creates no sidecar and leaves Engram alone -- so a host that runs
  it alongside gentle Engram sees exactly what it saw before.
* **`full`** may write, and only under `JAI_CTX_WIKI_PATH` /
  `JAI_CTX_SIDECAR_PATH`. It never writes `engram.db`, and re-ingesting the same
  note adds 0 rows.

No test touches `~/.engram`: every path is a `tmp_path`, every provider is a
deterministic fake, and no test makes a network call.
"""

import hashlib
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
sys.path.append(str(REPO / "src"))

from providers import KeywordProvider, Provider  # noqa: E402
from smart_retrieval import SmartRetrieval  # noqa: E402
from stores import EmbeddingStore, RerankStore  # noqa: E402

from jai_context_retrieval import (  # noqa: E402
    PROVENANCE_VERSION,
    WIKI_VERSION,
    ContextRetrieval,
    MODE_ENV,
    MODE_FULL,
    MODE_READ,
    MODES,
    SIDECAR_PATH_ENV,
    WIKI_PATH_ENV,
    content_hash,
    load_provenance,
    load_wiki,
    resolve_mode,
    resolve_sidecar_path,
    resolve_wiki_path,
)

BRIDGE = REPO / "tools" / "settings" / "settings_bridge.py"
GOLDEN = REPO / "tools" / "settings" / "test_plugin_settings.py"
EXAMPLE = REPO / "pi" / "smart-retrieval" / "settings.example.json"

# The result contract the facade must not grow. `degraded_reason` is the one key
# a degraded path adds and no path here degrades, so a search result is exactly
# these ten.
FROZEN_SEARCH_KEYS = {
    "id",
    "title",
    "content",
    "keyword_score",
    "semantic_score",
    "rerank_score",
    "fusion_score",
    "hybrid_score",
    "provider",
    "tier",
}
FROZEN_RELATED_KEYS = {"id", "title", "content", "similarity"}


class FakeSemanticProvider(Provider):
    """Deterministic 2-dim embed, no network, no disk.

    dim0 fires on "isolation", dim1 on "worktree", so the corpus below ranks
    the same way on every run and on every machine.
    """

    def embed(self, texts):
        return [
            [1.0 if "isolation" in t else 0.0, 1.0 if "worktree" in t else 0.0]
            for t in texts
        ]

    def rerank(self, query, docs):
        return []

    def is_available(self):
        return True

    def name(self):
        return "fake-semantic"


CORPUS = [
    {
        "id": 1,
        "title": "worktree",
        "content": "git worktree isolation notes",
        "keyword_score": 0.9,
    },
    {
        "id": 2,
        "title": "dataset",
        "content": "worktree dataset isolation",
        "keyword_score": 0.6,
    },
    {
        "id": 3,
        "title": "jargon",
        "content": "worktree unrelated jargon",
        "keyword_score": 0.3,
    },
]

QUERY = "worktree isolation"
NOTE_TITLE = "Review mode"
NOTE_CONTENT = "the review gate runs once per unit of work"


def make_retrieval(provider=None):
    """A retriever with in-memory caches and a fake provider: no I/O at all."""
    return SmartRetrieval(
        provider=FakeSemanticProvider() if provider is None else provider,
        store=EmbeddingStore(cache_path=None),
        rerank_store=RerankStore(cache_path=None),
    )


def sidecar_env(tmp_path, mode=MODE_READ):
    """The two sidecar paths, inside `tmp_path`, and nothing under `$HOME`."""
    return {
        MODE_ENV: mode,
        WIKI_PATH_ENV: str(tmp_path / "jai-context" / "wiki.json"),
        SIDECAR_PATH_ENV: str(tmp_path / "jai-context" / "provenance.json"),
    }


def full_mode(tmp_path):
    env = sidecar_env(tmp_path, MODE_FULL)
    return ContextRetrieval(retrieval=make_retrieval(), env=env)


def created_files(root):
    return sorted(
        str(path.relative_to(root)) for path in root.rglob("*") if path.is_file()
    )


# --------------------------------------------------------------------------
# 1. The mode: one name, a read default, and no silent fallback.
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    "raw,expected",
    [
        ("read", MODE_READ),
        ("full", MODE_FULL),
        (" FULL ", MODE_FULL),
        ("full\n", MODE_FULL),
        ("", MODE_READ),
        ("   ", MODE_READ),
    ],
)
def test_resolve_mode_reads_the_two_names_and_defaults_to_read(raw, expected):
    assert resolve_mode({MODE_ENV: raw}) == expected


def test_an_absent_variable_is_read_mode():
    assert resolve_mode({}) == MODE_READ


@pytest.mark.parametrize("raw", ["banana", "all", "write", "1", "read,full"])
def test_an_unknown_mode_raises_and_names_the_variable(raw):
    with pytest.raises(ValueError) as excinfo:
        resolve_mode({MODE_ENV: raw})
    message = str(excinfo.value)
    assert MODE_ENV in message
    assert raw in message
    for name in MODES:
        assert name in message


def test_the_facade_defaults_to_read_mode():
    facade = ContextRetrieval(retrieval=make_retrieval(), env={})
    assert facade.mode == MODE_READ
    assert facade.full is False


def test_an_explicit_mode_wins_over_the_environment():
    facade = ContextRetrieval(
        retrieval=make_retrieval(), env={MODE_ENV: MODE_FULL}, mode=MODE_READ
    )
    assert facade.mode == MODE_READ


def test_an_unknown_explicit_mode_raises():
    with pytest.raises(ValueError):
        ContextRetrieval(retrieval=make_retrieval(), mode="banana")


# --------------------------------------------------------------------------
# 2. Read mode is byte-identical to today's SmartRetrieval.
# --------------------------------------------------------------------------


@pytest.mark.parametrize("provider", [None, KeywordProvider()])
def test_search_is_byte_identical_to_smart_search(provider):
    retrieval = make_retrieval(provider)
    facade = ContextRetrieval(retrieval=retrieval, env=sidecar_env(Path("/nonexistent")))

    expected = retrieval.smart_search(QUERY, keyword_results=CORPUS)
    observed = facade.search(QUERY, keyword_results=CORPUS)

    # Both `json.dumps` calls without sort_keys: key *order* is part of the bytes.
    assert json.dumps(observed) == json.dumps(expected)


@pytest.mark.parametrize("provider", [None, KeywordProvider()])
def test_search_keeps_the_frozen_ten_keys(provider):
    facade = ContextRetrieval(
        retrieval=make_retrieval(provider), env=sidecar_env(Path("/nonexistent"))
    )
    results = facade.search(QUERY, keyword_results=CORPUS)
    assert results
    for row in results:
        assert set(row) == FROZEN_SEARCH_KEYS


def test_related_is_byte_identical_to_find_related():
    retrieval = make_retrieval()
    facade = ContextRetrieval(retrieval=retrieval, env=sidecar_env(Path("/nonexistent")))

    expected = retrieval.find_related(
        1, content="git worktree isolation notes", corpus=CORPUS, top_k=2
    )
    observed = facade.related(
        1, content="git worktree isolation notes", corpus=CORPUS, top_k=2
    )

    assert json.dumps(observed) == json.dumps(expected)
    assert observed
    for row in observed:
        assert set(row) == FROZEN_RELATED_KEYS
    assert facade.related_diagnostics == retrieval.related_diagnostics


def test_read_mode_creates_no_sidecar_and_no_directory(tmp_path):
    facade = ContextRetrieval(retrieval=make_retrieval(), env=sidecar_env(tmp_path))

    facade.search(QUERY, keyword_results=CORPUS)
    facade.related(1, content="git worktree isolation notes", corpus=CORPUS)
    index = facade.wiki_index()
    assert facade.provenance(1)["found"] is False
    assert facade.provenance(QUERY)["found"] is False

    assert (index["exists"], index["count"], index["notes"]) == (False, 0, [])
    # Nothing at all, not even the directory the paths point into.
    assert created_files(tmp_path) == []
    assert not (tmp_path / "jai-context").exists()


def test_read_mode_refuses_to_ingest_and_writes_nothing(tmp_path):
    facade = ContextRetrieval(retrieval=make_retrieval(), env=sidecar_env(tmp_path))

    with pytest.raises(PermissionError) as excinfo:
        facade.ingest_note(NOTE_TITLE, NOTE_CONTENT)

    message = str(excinfo.value)
    assert MODE_ENV in message
    assert MODE_FULL in message
    assert created_files(tmp_path) == []


# --------------------------------------------------------------------------
# 3. Full mode writes, only where it is told, and idempotently.
# --------------------------------------------------------------------------


def test_reingesting_the_same_note_adds_zero_rows(tmp_path):
    facade = full_mode(tmp_path)
    wiki = Path(sidecar_env(tmp_path)[WIKI_PATH_ENV])
    sidecar = Path(sidecar_env(tmp_path)[SIDECAR_PATH_ENV])

    first = facade.ingest_note(NOTE_TITLE, NOTE_CONTENT)
    assert first["added"] == 1
    assert first["total"] == 1
    wiki_after_first = wiki.read_bytes()
    sidecar_after_first = sidecar.read_bytes()

    second = facade.ingest_note(NOTE_TITLE, NOTE_CONTENT)

    assert second["added"] == 0
    assert second["total"] == 1
    assert second["id"] == first["id"]
    assert second["content_hash"] == first["content_hash"] == hashlib.sha256(
        NOTE_CONTENT.encode("utf-8")
    ).hexdigest()
    # Zero rows is not "the same count after a rewrite": the bytes did not move.
    assert wiki.read_bytes() == wiki_after_first
    assert sidecar.read_bytes() == sidecar_after_first
    assert len(load_wiki(wiki)) == 1
    assert len(load_provenance(sidecar)) == 1
    assert facade.wiki_index()["count"] == 1


def test_a_different_note_adds_one_row(tmp_path):
    facade = full_mode(tmp_path)

    first = facade.ingest_note(NOTE_TITLE, NOTE_CONTENT)
    second = facade.ingest_note("Cache keys", "the rerank cache keys on one document")

    assert (first["added"], second["added"]) == (1, 1)
    assert second["total"] == 2
    assert second["id"] == first["id"] + 1
    assert [note["id"] for note in facade.wiki_index()["notes"]] == [
        first["id"],
        second["id"],
    ]


def test_full_mode_writes_only_under_the_two_configured_paths(tmp_path):
    wiki = tmp_path / "jai-context" / "wiki.json"
    sidecar = tmp_path / "jai-context" / "provenance.json"
    engram_db = tmp_path / "engram.db"
    engram_db.write_bytes(b"SQLite format 3\x00stand-in for the real store")
    before = (engram_db.read_bytes(), engram_db.stat().st_mtime_ns)
    env = {
        MODE_ENV: MODE_FULL,
        WIKI_PATH_ENV: str(wiki),
        SIDECAR_PATH_ENV: str(sidecar),
        "NAN_ENGRAM_DB": str(engram_db),
    }
    facade = ContextRetrieval(retrieval=make_retrieval(), env=env)

    facade.ingest_note(NOTE_TITLE, NOTE_CONTENT)
    facade.search(QUERY, keyword_results=CORPUS)
    facade.related(1, content="git worktree isolation notes", corpus=CORPUS)
    facade.wiki_index()
    facade.provenance(1)

    assert created_files(tmp_path) == [
        "engram.db",
        "jai-context/provenance.json",
        "jai-context/wiki.json",
    ]
    # `engram.db` is a read-only store: full mode never writes it, not even a
    # timestamp.
    assert (engram_db.read_bytes(), engram_db.stat().st_mtime_ns) == before


def test_the_default_paths_sit_under_the_engram_home(monkeypatch, tmp_path):
    home = tmp_path / "home"
    monkeypatch.setenv("HOME", str(home))
    default_dir = home / ".engram" / "smart-retrieval" / "jai-context"

    assert resolve_wiki_path({}) == str(default_dir / "wiki.json")
    assert resolve_sidecar_path({}) == str(default_dir / "provenance.json")

    facade = ContextRetrieval(retrieval=make_retrieval(), env={MODE_ENV: MODE_FULL})
    facade.ingest_note(NOTE_TITLE, NOTE_CONTENT)

    assert (default_dir / "wiki.json").is_file()
    assert (default_dir / "provenance.json").is_file()
    # Nothing outside that directory: not the real store, not the caches.
    assert created_files(home) == [
        ".engram/smart-retrieval/jai-context/provenance.json",
        ".engram/smart-retrieval/jai-context/wiki.json",
    ]


def test_an_explicit_path_wins_over_the_environment(tmp_path):
    env = sidecar_env(tmp_path, MODE_FULL)
    explicit = tmp_path / "elsewhere" / "notes.json"
    facade = ContextRetrieval(
        retrieval=make_retrieval(), env=env, wiki_path=str(explicit)
    )

    facade.ingest_note(NOTE_TITLE, NOTE_CONTENT)

    assert explicit.is_file()
    assert not Path(env[WIKI_PATH_ENV]).exists()


# --------------------------------------------------------------------------
# 4. The wiki index is a read-only view.
# --------------------------------------------------------------------------


def test_the_wiki_index_shape(tmp_path):
    facade = full_mode(tmp_path)
    note = facade.ingest_note(NOTE_TITLE, NOTE_CONTENT)

    index = facade.wiki_index()

    assert set(index) == {"mode", "path", "exists", "count", "notes"}
    assert index["mode"] == MODE_FULL
    assert index["exists"] is True
    assert index["count"] == 1
    assert set(index["notes"][0]) == {"id", "title", "content_hash", "created_at"}
    assert index["notes"][0]["id"] == note["id"]
    assert index["notes"][0]["title"] == NOTE_TITLE


def test_a_missing_wiki_is_an_empty_index_and_not_a_write(tmp_path):
    facade = full_mode(tmp_path)

    index = facade.wiki_index()

    assert (index["exists"], index["count"], index["notes"]) == (False, 0, [])
    assert created_files(tmp_path) == []


def test_a_corrupt_wiki_is_an_empty_index_and_is_not_rewritten(tmp_path):
    env = sidecar_env(tmp_path, MODE_FULL)
    facade = ContextRetrieval(retrieval=make_retrieval(), env=env)
    wiki = Path(env[WIKI_PATH_ENV])
    wiki.parent.mkdir(parents=True)
    wiki.write_text("{this is not json", encoding="utf-8")

    index = facade.wiki_index()

    assert (index["exists"], index["count"]) == (True, 0)
    assert wiki.read_text(encoding="utf-8") == "{this is not json"


def test_the_wiki_file_carries_a_version_marker(tmp_path):
    # A future shape change must be able to refuse an old file instead of
    # misreading it, so the marker is part of the format.
    facade = full_mode(tmp_path)
    facade.ingest_note(NOTE_TITLE, NOTE_CONTENT)
    payload = json.loads(Path(sidecar_env(tmp_path)[WIKI_PATH_ENV]).read_text("utf-8"))
    provenance = json.loads(
        Path(sidecar_env(tmp_path)[SIDECAR_PATH_ENV]).read_text("utf-8")
    )
    assert payload["version"] == WIKI_VERSION
    assert provenance["version"] == PROVENANCE_VERSION


# --------------------------------------------------------------------------
# 5. Provenance is a side channel, never a result key.
# --------------------------------------------------------------------------


def test_provenance_reports_the_recorded_note(tmp_path):
    facade = full_mode(tmp_path)
    note = facade.ingest_note(NOTE_TITLE, NOTE_CONTENT)

    record = facade.provenance(note["id"])

    assert set(record) == {
        "mode",
        "kind",
        "key",
        "found",
        "id",
        "title",
        "content_hash",
        "source",
        "recorded_at",
    }
    assert record["mode"] == MODE_FULL
    assert record["found"] is True
    assert record["kind"] == "note"
    assert record["key"] == "id:%d" % note["id"]
    assert record["id"] == note["id"]
    assert record["title"] == NOTE_TITLE
    assert record["content_hash"] == content_hash(NOTE_CONTENT)
    assert record["source"] == "ingest_note"
    assert record["recorded_at"]


def test_an_unknown_id_and_a_query_are_not_found_and_cost_no_write(tmp_path):
    facade = full_mode(tmp_path)
    note = facade.ingest_note(NOTE_TITLE, NOTE_CONTENT)
    wiki_bytes = Path(sidecar_env(tmp_path)[WIKI_PATH_ENV]).read_bytes()
    sidecar_bytes = Path(sidecar_env(tmp_path)[SIDECAR_PATH_ENV]).read_bytes()

    assert facade.provenance(note["id"] + 1000)["found"] is False
    # A string is a query, even when it is a number: the two ledgers are keyed
    # apart, so a digit-only query can never report a note's provenance.
    query = facade.provenance(str(note["id"]))
    assert (query["kind"], query["found"]) == ("query", False)
    assert query["key"] == str(note["id"])

    assert Path(sidecar_env(tmp_path)[WIKI_PATH_ENV]).read_bytes() == wiki_bytes
    assert Path(sidecar_env(tmp_path)[SIDECAR_PATH_ENV]).read_bytes() == sidecar_bytes


def test_a_provenance_value_is_never_a_value_the_facade_accepts():
    facade = ContextRetrieval(retrieval=make_retrieval(), env={})
    with pytest.raises(TypeError):
        facade.provenance(None)
    with pytest.raises(TypeError):
        facade.provenance(1.5)


def test_a_result_never_carries_provenance(tmp_path):
    facade = full_mode(tmp_path)
    facade.ingest_note(NOTE_TITLE, NOTE_CONTENT)

    rows = facade.search(QUERY, keyword_results=CORPUS) + facade.related(
        1, content="git worktree isolation notes", corpus=CORPUS
    )

    assert rows
    for row in rows:
        assert not {
            "provenance",
            "content_hash",
            "wiki",
            "wiki_path",
            "sidecar",
            "sidecar_path",
            "mode",
        } & set(row)


# --------------------------------------------------------------------------
# 6. The module ships as a flat module, and `smart_retrieval` does not move.
# --------------------------------------------------------------------------


def test_pyproject_ships_the_module_and_keeps_smart_retrieval():
    import tomllib

    data = tomllib.loads((REPO / "pyproject.toml").read_text(encoding="utf-8"))
    modules = data["tool"]["setuptools"]["py-modules"]
    assert "jai_context_retrieval" in modules
    assert "smart_retrieval" in modules
    assert (REPO / "src" / "jai_context_retrieval.py").is_file()


# --------------------------------------------------------------------------
# 7. The settings bridge golden output stays byte-identical.
# --------------------------------------------------------------------------


def bridge_stdout(settings):
    """Run the bridge over a settings dict and return (proc, stdout)."""
    import tempfile

    handle = tempfile.NamedTemporaryFile(
        mode="w", suffix=".json", delete=False, encoding="utf-8"
    )
    try:
        handle.write(json.dumps(settings))
        handle.close()
        result = subprocess.run(
            [sys.executable, str(BRIDGE), handle.name],
            capture_output=True,
            text=True,
            cwd=str(REPO),
        )
        return result
    finally:
        os.unlink(handle.name)


def golden_module():
    spec = importlib.util.spec_from_file_location("_golden_settings", GOLDEN)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_bridge_golden_output_is_still_byte_identical():
    golden = golden_module().TestValidFileOutputIsUnchanged

    result = bridge_stdout(golden.SETTINGS)

    assert result.returncode == 0, result.stderr
    assert result.stderr == ""
    assert result.stdout == golden.EXPECTED_STDOUT


def test_the_context_mode_is_appended_last_in_the_mapping():
    sys.path.insert(0, str(REPO / "tools" / "settings"))
    import settings_bridge

    assert list(settings_bridge.MAPPING)[-1] == "jaiContextMode"
    assert settings_bridge.MAPPING["jaiContextMode"] == MODE_ENV
    assert settings_bridge.SCHEMA["jaiContextMode"]["enum"] == list(MODES)


def test_the_shipped_example_ships_the_mode_as_null_and_emits_nothing_new():
    shipped = json.loads(EXAMPLE.read_text(encoding="utf-8"))
    assert "jaiContextMode" in shipped
    assert shipped["jaiContextMode"] is None

    result = subprocess.run(
        [sys.executable, str(BRIDGE), str(EXAMPLE)],
        capture_output=True,
        text=True,
        cwd=str(REPO),
    )
    assert result.returncode == 0, result.stderr
    assert MODE_ENV not in result.stdout
