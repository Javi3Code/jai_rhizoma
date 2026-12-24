"""JAI Context Retrieval: the facade over SmartRetrieval, and its two modes.

Spec: `odd/tasks/jai-context-retrieval.md`, T3 (S0, S2, S5) and T4 (S0, S1, S2).

The two modes are the whole point of this file:

* **`read`** is today's behaviour, byte for byte. The facade delegates, adds no
  result key, creates no sidecar and leaves Engram alone -- so a host that runs
  it alongside gentle Engram sees exactly what it saw before.
* **`full`** may write, and only under `JAI_CTX_WIKI_PATH` /
  `JAI_CTX_SIDECAR_PATH`. It never writes `engram.db`, and re-ingesting the same
  note adds 0 rows.

T4 adds three context-memory features and no result key: `context_links()`
(backlinks and unlinked mentions from a 3+ character term scan), the provenance
side channel's `source_path` / `created_at` / `updated_at`, and
`record_invalidations()` -- the producer that turns an explicit `supersedes: <id>`
marker into the sidecar `rhizoma/memory/contradiction.py` already reads.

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

from contradiction import (  # noqa: E402
    INVALIDATIONS_FILENAME,
    load_invalidations,
    resolve_invalidations,
    save_invalidations,
)
from providers import KeywordProvider, Provider  # noqa: E402
from rhizoma_core import SmartRetrieval  # noqa: E402
from stores import EmbeddingStore, RerankStore  # noqa: E402

from rhizoma import (  # noqa: E402
    LINKS_FILENAME,
    LINKS_VERSION,
    PROVENANCE_VERSION,
    SUPERSEDES_MARKER,
    WIKI_VERSION,
    ContextRetrieval,
    MODE_ENV,
    MODE_FULL,
    MODE_READ,
    MODES,
    SIDECAR_PATH_ENV,
    WIKI_PATH_ENV,
    content_hash,
    derive_links,
    load_links,
    load_provenance,
    load_wiki,
    note_terms,
    resolve_links_path,
    resolve_mode,
    resolve_sidecar_path,
    resolve_wiki_path,
    save_wiki,
    supersedes_targets,
)

BRIDGE = REPO / "tools" / "settings" / "settings_bridge.py"
GOLDEN = REPO / "tools" / "settings" / "test_plugin_settings.py"
EXAMPLE = REPO / "pi" / "rhizoma" / "settings.example.json"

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


def note_row(note_id, title, content, **extra):
    """One wiki row as `ingest_note` writes it, without needing full mode.

    A read-mode test needs notes the facade is not allowed to create, so the row
    is written with the module's own `save_wiki`.
    """
    row = {
        "id": note_id,
        "title": title,
        "content": content,
        "content_hash": content_hash(content),
        "source_path": "",
        "created_at": "2026-01-%02dT00:00:00+00:00" % note_id,
        "updated_at": "2026-01-%02dT00:00:00+00:00" % note_id,
    }
    row.update(extra)
    return row


def write_wiki(tmp_path, notes, mode=MODE_READ):
    """Write the note rows with `save_wiki` and return a facade over them."""
    env = sidecar_env(tmp_path, mode)
    save_wiki(env[WIKI_PATH_ENV], notes)
    return ContextRetrieval(retrieval=make_retrieval(), env=env)


# Note 1 is the subject; 2, 3 and 6 link to it, 4 mentions it without linking,
# 5 mentions it not at all.
LINKS_NOTES = [
    note_row(1, "Review mode", "the review gate runs once per unit of work"),
    note_row(2, "Gate log", "see [[Review mode]] before the gate closes"),
    note_row(3, "Id link", "the same note by id: [[1]]"),
    note_row(4, "Unlinked", "review mode notes that never link back"),
    note_row(5, "Unrelated", "the worktree dataset cache keys"),
    note_row(6, "Case", "a [[review MODE]] link and a [[nope]] that resolves to nothing"),
]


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
        "source_path",
        "created_at",
        "updated_at",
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
    assert record["source_path"] == ""
    assert record["created_at"] == note["created_at"]
    assert record["updated_at"] == note["created_at"]
    assert record["recorded_at"]


def test_provenance_reports_the_note_source_path(tmp_path):
    facade = full_mode(tmp_path)

    note = facade.ingest_note(NOTE_TITLE, NOTE_CONTENT, source_path="~/notes/review.md")
    record = facade.provenance(note["id"])

    assert record["source_path"] == "~/notes/review.md"
    assert record["content_hash"] == content_hash(NOTE_CONTENT)
    assert record["created_at"] == note["created_at"]
    assert record["updated_at"] == note["created_at"]


def test_a_row_written_before_the_new_fields_is_still_read(tmp_path):
    # PRESERVE: a `wiki.json` written by T3 has neither `source_path` nor
    # `updated_at`, and reading it must not blank what it does carry.
    env = sidecar_env(tmp_path, MODE_FULL)
    save_wiki(
        env[WIKI_PATH_ENV],
        [
            {
                "id": 1,
                "title": NOTE_TITLE,
                "content": NOTE_CONTENT,
                "content_hash": content_hash(NOTE_CONTENT),
                "created_at": "2026-01-01T00:00:00+00:00",
            }
        ],
    )
    facade = ContextRetrieval(retrieval=make_retrieval(), env=env)

    record = facade.provenance(1)

    assert (record["found"], record["source_path"]) == (True, "")
    assert record["created_at"] == "2026-01-01T00:00:00+00:00"
    assert record["updated_at"] == record["created_at"]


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
            "links",
            "links_path",
            "backlinks",
            "unlinked_mentions",
            "invalidation",
            "invalidations_path",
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


def test_the_context_mode_is_mapped_and_keeps_its_line_order():
    sys.path.insert(0, str(REPO / "tools" / "settings"))
    import settings_bridge

    # T4 appends the two write locations after it, the keyword-index opt-in
    # (P3b) appends after those, and the Engram bound opt-in (s6-backlog T1)
    # appends after that, so the mode is now the fifth from last and every
    # line it printed for T2/T3 keeps its position.
    assert list(settings_bridge.MAPPING)[-5] == "jaiContextMode"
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


# --------------------------------------------------------------------------
# 8. Links: backlinks and unlinked mentions, deterministic, no model.
# --------------------------------------------------------------------------


def test_the_links_record_shape(tmp_path):
    facade = write_wiki(tmp_path, LINKS_NOTES)

    links = facade.context_links(1)

    assert set(links) == {
        "mode",
        "kind",
        "key",
        "note",
        "title",
        "terms",
        "backlinks",
        "unlinked_mentions",
        "links_path",
        "written",
        "added",
        "total",
    }
    assert links["mode"] == MODE_READ
    assert (links["kind"], links["key"], links["note"]) == ("note", "id:1", 1)
    assert links["title"] == "Review mode"
    assert links["terms"] == ["mode", "review"]
    for row in links["backlinks"]:
        assert set(row) == {"id", "title", "link"}
    for row in links["unlinked_mentions"]:
        assert set(row) == {"id", "title", "terms"}


def test_backlinks_come_from_explicit_wiki_links_by_title_and_by_id(tmp_path):
    facade = write_wiki(tmp_path, LINKS_NOTES)

    links = facade.context_links(1)

    # Note 2 links by title, note 3 by id, note 6 with a different case; the
    # `[[nope]]` names no note and so links to nothing.
    assert [(row["id"], row["link"]) for row in links["backlinks"]] == [
        (2, "Review mode"),
        (3, "1"),
        (6, "review MODE"),
    ]


def test_unlinked_mentions_are_notes_that_never_link_to_the_subject(tmp_path):
    facade = write_wiki(tmp_path, LINKS_NOTES)

    links = facade.context_links(1)

    assert [row["id"] for row in links["unlinked_mentions"]] == [4]
    assert links["unlinked_mentions"][0]["terms"] == ["mode", "review"]
    # A note that links is a backlink and never also an unlinked mention, the
    # subject is never its own mention, and note 5 uses neither term.
    mentioned = [row["id"] for row in links["unlinked_mentions"]]
    for absent in (1, 2, 3, 5, 6):
        assert absent not in mentioned


def test_only_three_character_terms_are_scanned(tmp_path):
    notes = [
        note_row(1, "AI ops", "the pipeline"),
        note_row(2, "Runbook", "ai ops on call"),
        note_row(3, "Letters", "we had ai on"),
    ]
    facade = write_wiki(tmp_path, notes)

    links = facade.context_links(1)

    # `ai` is two characters and is not a term, so it cannot make note 3 a
    # mention; nor is a function word a term.
    assert links["terms"] == ["ops"]
    assert [row["id"] for row in links["unlinked_mentions"]] == [2]
    assert note_terms("ai ops on call") == ["call", "ops"]
    assert note_terms("the gate and the mode") == ["gate", "mode"]


def test_a_mention_needs_every_term_not_one_of_them(tmp_path):
    notes = [
        note_row(1, "Review gate", "the policy"),
        note_row(2, "Half", "the review only"),
        note_row(3, "Whole", "the review gate closes"),
    ]
    facade = write_wiki(tmp_path, notes)

    links = facade.context_links(1)

    assert links["terms"] == ["gate", "review"]
    assert [row["id"] for row in links["unlinked_mentions"]] == [3]


def test_links_are_ordered_by_note_id_not_by_file_order(tmp_path):
    facade = write_wiki(tmp_path, list(reversed(LINKS_NOTES)))

    links = facade.context_links("Review mode")

    assert [row["id"] for row in links["backlinks"]] == [2, 3, 6]
    assert [row["id"] for row in links["unlinked_mentions"]] == [4]


def test_a_query_subject_has_no_backlinks_and_matches_notes_by_terms(tmp_path):
    facade = write_wiki(tmp_path, LINKS_NOTES)

    links = facade.context_links("worktree dataset")

    assert (links["kind"], links["note"], links["title"]) == ("query", None, "")
    assert links["key"] == "terms:dataset+worktree"
    assert links["backlinks"] == []
    assert [row["id"] for row in links["unlinked_mentions"]] == [5]


def test_a_query_that_matches_nothing_is_empty_and_does_not_raise(tmp_path):
    facade = write_wiki(tmp_path, LINKS_NOTES)

    links = facade.context_links("kubernetes")

    assert links["terms"] == ["kubernetes"]
    assert (links["backlinks"], links["unlinked_mentions"]) == ([], [])


def test_an_unknown_note_id_derives_nothing(tmp_path):
    facade = write_wiki(tmp_path, LINKS_NOTES)

    links = facade.context_links(99)

    assert (links["kind"], links["key"], links["title"]) == ("note", "id:99", "")
    assert (
        links["terms"],
        links["backlinks"],
        links["unlinked_mentions"],
    ) == ([], [], [])


@pytest.mark.parametrize("value", [None, True, 1.5, {"id": 1}, ["Review mode"]])
def test_a_link_subject_is_an_id_or_a_query_and_nothing_else(value):
    facade = ContextRetrieval(retrieval=make_retrieval(), env={})
    with pytest.raises(TypeError):
        facade.context_links(value)


def test_derive_links_is_pure_over_the_note_rows():
    first = derive_links(LINKS_NOTES, 1)
    second = derive_links(list(reversed(LINKS_NOTES)), 1)

    # The derivation reads the rows and nothing else: the same rows in another
    # file order are the same record.
    assert first == second
    assert [row["id"] for row in first["backlinks"]] == [2, 3, 6]


def test_read_mode_derives_links_in_memory_and_writes_nothing(tmp_path):
    facade = write_wiki(tmp_path, LINKS_NOTES)
    before = created_files(tmp_path)

    links = facade.context_links(1)

    assert links["backlinks"] and links["unlinked_mentions"]
    assert (links["written"], links["added"], links["total"]) == (False, 0, 0)
    assert links["links_path"] == resolve_links_path(
        str(tmp_path / "jai-context" / "wiki.json")
    )
    assert created_files(tmp_path) == before
    assert not Path(links["links_path"]).exists()


def test_read_mode_without_a_wiki_derives_nothing_and_writes_nothing(tmp_path):
    facade = ContextRetrieval(retrieval=make_retrieval(), env=sidecar_env(tmp_path))

    links = facade.context_links(1)

    assert (links["backlinks"], links["unlinked_mentions"]) == ([], [])
    assert created_files(tmp_path) == []


def test_full_mode_persists_the_links_once_and_idempotently(tmp_path):
    facade = full_mode(tmp_path)
    for row in LINKS_NOTES:
        facade.ingest_note(row["title"], row["content"])
    wiki = Path(sidecar_env(tmp_path)[WIKI_PATH_ENV])
    wiki_bytes = wiki.read_bytes()

    first = facade.context_links(1)
    links_file = Path(first["links_path"])
    bytes_after_first = links_file.read_bytes()

    assert (first["written"], first["added"], first["total"]) == (True, 1, 1)
    assert [row["id"] for row in load_links(links_file)[0]["backlinks"]] == [2, 3, 6]

    second = facade.context_links(1)

    # 0 rows is not "the same count after a rewrite": the bytes did not move.
    assert (second["written"], second["added"], second["total"]) == (False, 0, 1)
    assert links_file.read_bytes() == bytes_after_first
    # The notes are an input, never a write.
    assert wiki.read_bytes() == wiki_bytes


def test_a_changed_wiki_rewrites_the_one_row_instead_of_appending(tmp_path):
    facade = full_mode(tmp_path)
    facade.ingest_note("Review mode", "the review gate runs once per unit of work")
    facade.context_links(1)
    assert len(load_links(facade.links_path)) == 1

    facade.ingest_note("Gate log", "see [[Review mode]] before the gate closes")
    changed = facade.context_links(1)

    assert (changed["written"], changed["added"], changed["total"]) == (True, 1, 1)
    rows = load_links(facade.links_path)
    assert len(rows) == 1
    assert [row["id"] for row in rows[0]["backlinks"]] == [2]


def test_each_subject_is_one_row_in_the_links_sidecar(tmp_path):
    facade = full_mode(tmp_path)
    for row in LINKS_NOTES:
        facade.ingest_note(row["title"], row["content"])

    facade.context_links(1)
    second = facade.context_links("worktree dataset")

    assert second["total"] == 2
    assert sorted(row["key"] for row in load_links(facade.links_path)) == [
        "id:1",
        "terms:dataset+worktree",
    ]


def test_a_subject_that_derives_nothing_is_not_persisted(tmp_path):
    facade = full_mode(tmp_path)
    facade.ingest_note(NOTE_TITLE, NOTE_CONTENT)

    links = facade.context_links(99)

    assert (links["written"], links["added"], links["total"]) == (False, 0, 0)
    assert not Path(links["links_path"]).exists()


def test_the_links_file_sits_beside_the_notes_and_carries_a_version(tmp_path):
    facade = full_mode(tmp_path)
    facade.ingest_note("Review mode", "the review gate runs once per unit of work")

    facade.context_links(1)

    links_file = Path(sidecar_env(tmp_path)[WIKI_PATH_ENV]).with_name(LINKS_FILENAME)
    assert Path(facade.links_path) == links_file
    payload = json.loads(links_file.read_text(encoding="utf-8"))
    assert payload["version"] == LINKS_VERSION
    assert len(payload["links"]) == 1
    assert payload["links"][0]["content_hash"] == load_links(links_file)[0][
        "content_hash"
    ]


def test_a_corrupt_links_sidecar_is_replaced_not_trusted(tmp_path):
    facade = full_mode(tmp_path)
    facade.ingest_note("Review mode", "the review gate runs once per unit of work")
    links_file = Path(facade.links_path)
    links_file.parent.mkdir(parents=True, exist_ok=True)
    links_file.write_text("{not json", encoding="utf-8")

    links = facade.context_links(1)

    assert links["written"] is True
    assert links["total"] == 1


# --------------------------------------------------------------------------
# 9. The invalidation producer: an explicit marker, never an inference.
# --------------------------------------------------------------------------


def marker_note(target):
    return f"the endpoint is the new one\n{SUPERSEDES_MARKER}: {target}"


def two_notes(facade, marker=True):
    """The older note, and a newer one that supersedes it (or does not)."""
    old = facade.ingest_note("Endpoint", "the endpoint is http://127.0.0.1:8000/v1")
    content = (
        marker_note(old["id"])
        if marker
        else "the endpoint is http://127.0.0.1:9000/v1"
    )
    new = facade.ingest_note("Endpoint change", content)
    return old, new


def test_an_explicit_marker_writes_one_invalidation_entry(tmp_path):
    facade = full_mode(tmp_path)
    old, new = two_notes(facade)

    report = facade.record_invalidations()

    assert (report["markers"], report["added"], report["written"]) == (1, 1, True)
    assert (report["rows_before"], report["rows_after"]) == (0, 1)
    assert report["invalidated"] == [old["id"]]

    entries = load_invalidations(facade.invalidations_path)
    assert len(entries) == 1
    entry = entries[0]
    assert entry["id"] == old["id"]
    assert entry["superseded_by"] == new["id"]
    assert (entry["kind"], entry["relation"]) == ("temporal_change", "supersedes")
    assert entry["weight"] == 1.0
    assert entry["valid_at"] == old["created_at"]
    assert entry["invalid_at"] == new["created_at"]
    assert entry["expired_at"]

    # The reader that already exists accepts what the producer wrote: the older
    # memory is the one whose window closes, and the newer one stays.
    in_force = resolve_invalidations([{"id": old["id"]}, {"id": new["id"]}], entries)
    assert set(in_force) == {old["id"]}


def test_the_invalidation_report_shape(tmp_path):
    facade = full_mode(tmp_path)
    two_notes(facade)

    report = facade.record_invalidations()

    assert set(report) == {
        "mode",
        "path",
        "markers",
        "added",
        "written",
        "rows_before",
        "rows_after",
        "unresolved",
        "invalidated",
        "entries",
    }
    assert report["mode"] == MODE_FULL
    assert report["path"] == facade.invalidations_path
    assert [entry["id"] for entry in report["entries"]] == report["invalidated"]


def test_no_marker_writes_no_invalidations_file(tmp_path):
    facade = full_mode(tmp_path)
    two_notes(facade, marker=False)

    report = facade.record_invalidations()

    assert (report["markers"], report["added"], report["written"]) == (0, 0, False)
    assert report["unresolved"] == []
    assert not Path(facade.invalidations_path).exists()
    assert created_files(tmp_path) == [
        "jai-context/provenance.json",
        "jai-context/wiki.json",
    ]


@pytest.mark.parametrize(
    "content",
    [
        "the note supersedes 1, and the word appears in prose",
        "supersedes: see the note above",
        "supersedes one",
        "we say supersedes: 1 inside a sentence",
        "supersedes:",
    ],
)
def test_prose_that_carries_the_marker_word_is_not_a_marker(tmp_path, content):
    facade = full_mode(tmp_path)
    facade.ingest_note("Old", "the endpoint is a")
    facade.ingest_note("Prose", content)

    report = facade.record_invalidations()

    assert (report["markers"], report["added"], report["written"]) == (0, 0, False)
    assert supersedes_targets(content) == []
    assert load_invalidations(facade.invalidations_path) == []


def test_the_marker_is_case_insensitive_and_may_be_indented(tmp_path):
    facade = full_mode(tmp_path)
    old = facade.ingest_note("Old", "the endpoint is a")
    facade.ingest_note("New", f"  {SUPERSEDES_MARKER.upper()}: {old['id']}  ")

    report = facade.record_invalidations()

    assert (report["markers"], report["added"]) == (1, 1)


def test_a_note_read_from_a_crlf_file_still_carries_its_marker(tmp_path):
    # Notes come from files, and a file written on another platform ends its
    # lines with `\r\n`: the marker line has to survive the carriage return.
    facade = full_mode(tmp_path)
    old = facade.ingest_note("Old", "the endpoint is a")
    facade.ingest_note("New", f"the endpoint is b\r\n{SUPERSEDES_MARKER}: {old['id']}\r\n")

    report = facade.record_invalidations()

    assert (report["markers"], report["added"]) == (1, 1)


def test_a_marker_naming_an_unknown_note_stays_unknown(tmp_path):
    facade = full_mode(tmp_path)
    facade.ingest_note("Orphan", marker_note(99))

    report = facade.record_invalidations()

    assert (report["markers"], report["added"], report["written"]) == (1, 0, False)
    assert report["invalidated"] == []
    assert report["unresolved"] == [
        {"note": 1, "marker": "supersedes: 99", "reason": "unknown note id"}
    ]
    # Unknown stays unknown: nothing is written and nothing is invented.
    assert not Path(facade.invalidations_path).exists()


def test_a_note_cannot_supersede_itself(tmp_path):
    facade = full_mode(tmp_path)
    facade.ingest_note("Loop", marker_note(1))

    report = facade.record_invalidations()

    assert (report["markers"], report["added"], report["written"]) == (1, 0, False)
    assert report["unresolved"][0]["reason"] == "a note cannot supersede itself"


def test_one_note_may_supersede_two_notes(tmp_path):
    facade = full_mode(tmp_path)
    facade.ingest_note("A", "the first fact")
    facade.ingest_note("B", "the second fact")
    facade.ingest_note("C", f"{marker_note(1)}\n{marker_note(2)}")

    report = facade.record_invalidations()

    assert (report["markers"], report["added"]) == (2, 2)
    assert report["invalidated"] == [1, 2]


def test_recording_is_idempotent_and_preserves_entries_it_did_not_write(tmp_path):
    facade = full_mode(tmp_path)
    two_notes(facade)
    # An entry the other producer (`contradiction.InvalidationStage`) wrote.
    save_invalidations(
        facade.invalidations_path,
        [
            {
                "id": 900,
                "kind": "contradiction",
                "relation": "contradicts",
                "superseded_by": 901,
                "weight": 1.0,
                "valid_at": None,
                "invalid_at": None,
                "expired_at": 1.0,
            }
        ],
    )

    first = facade.record_invalidations()
    path = Path(facade.invalidations_path)
    bytes_after_first = path.read_bytes()

    assert (first["rows_before"], first["added"], first["rows_after"]) == (1, 1, 2)

    second = facade.record_invalidations()

    assert second["added"] == 0
    assert (second["written"], second["rows_before"], second["rows_after"]) == (
        False,
        2,
        2,
    )
    assert second["unresolved"] == []
    assert path.read_bytes() == bytes_after_first
    kinds = sorted(entry["kind"] for entry in load_invalidations(path))
    assert kinds == ["contradiction", "temporal_change"]


def test_the_producer_refuses_in_read_mode_and_writes_nothing(tmp_path):
    facade = ContextRetrieval(retrieval=make_retrieval(), env=sidecar_env(tmp_path))

    with pytest.raises(PermissionError) as excinfo:
        facade.record_invalidations()

    message = str(excinfo.value)
    assert MODE_ENV in message
    assert MODE_FULL in message
    assert created_files(tmp_path) == []


def test_a_disabled_invalidations_path_raises_naming_the_variable(tmp_path):
    env = {**sidecar_env(tmp_path, MODE_FULL), "NAN_INVALIDATIONS_PATH": "-"}
    facade = ContextRetrieval(retrieval=make_retrieval(), env=env)
    two_notes(facade)

    with pytest.raises(ValueError) as excinfo:
        facade.record_invalidations()

    assert "NAN_INVALIDATIONS_PATH" in str(excinfo.value)


def test_an_explicit_invalidations_path_is_used(tmp_path):
    explicit = tmp_path / "elsewhere" / "invalidations.json"
    env = {
        **sidecar_env(tmp_path, MODE_FULL),
        "NAN_INVALIDATIONS_PATH": str(explicit),
    }
    facade = ContextRetrieval(retrieval=make_retrieval(), env=env)
    two_notes(facade)

    report = facade.record_invalidations()

    assert facade.invalidations_path == str(explicit)
    assert report["path"] == str(explicit)
    assert explicit.is_file()
    beside_provenance = Path(
        sidecar_env(tmp_path)[SIDECAR_PATH_ENV]
    ).with_name(INVALIDATIONS_FILENAME)
    assert not beside_provenance.exists()


def test_the_invalidations_sidecar_sits_beside_the_provenance_sidecar(tmp_path):
    facade = full_mode(tmp_path)

    assert Path(facade.invalidations_path) == Path(
        sidecar_env(tmp_path)[SIDECAR_PATH_ENV]
    ).with_name(INVALIDATIONS_FILENAME)


def test_the_producer_never_writes_engram_db(tmp_path):
    engram_db = tmp_path / "engram.db"
    engram_db.write_bytes(b"SQLite format 3\x00stand-in for the real store")
    before = (engram_db.read_bytes(), engram_db.stat().st_mtime_ns)
    env = {**sidecar_env(tmp_path, MODE_FULL), "NAN_ENGRAM_DB": str(engram_db)}
    facade = ContextRetrieval(retrieval=make_retrieval(), env=env)
    two_notes(facade)

    facade.record_invalidations()

    assert (engram_db.read_bytes(), engram_db.stat().st_mtime_ns) == before
    assert created_files(tmp_path) == [
        "engram.db",
        "jai-context/invalidations.json",
        "jai-context/provenance.json",
        "jai-context/wiki.json",
    ]


def test_the_module_does_not_import_sqlite3():
    source = (REPO / "src" / "rhizoma" / "facade.py").read_text(encoding="utf-8")
    assert "import sqlite3" not in source


# --------------------------------------------------------------------------
# 10. The two write locations are settings keys, appended last and silent.
# --------------------------------------------------------------------------


def test_the_wiki_and_sidecar_paths_are_appended_last():
    sys.path.insert(0, str(REPO / "tools" / "settings"))
    import settings_bridge

    # The two write paths stay the last two of the older families; the
    # keyword-index opt-in (P3b) is appended after them, then the Engram bound
    # opt-in (s6-backlog T1) last of all.
    assert list(settings_bridge.MAPPING)[-4:] == [
        "jaiWikiPath", "jaiSidecarPath", "keywordIndex", "engramBound",
    ]
    assert settings_bridge.MAPPING["jaiWikiPath"] == WIKI_PATH_ENV
    assert settings_bridge.MAPPING["jaiSidecarPath"] == SIDECAR_PATH_ENV
    for key in ("jaiWikiPath", "jaiSidecarPath"):
        assert settings_bridge.SCHEMA[key] == {"type": "string", "nullable": True}
        assert not settings_bridge.is_forbidden_key(key)


def test_the_shipped_example_ships_the_two_paths_as_null():
    shipped = json.loads(EXAMPLE.read_text(encoding="utf-8"))

    assert list(shipped)[-2:] == ["jaiWikiPath", "jaiSidecarPath"]
    assert shipped["jaiWikiPath"] is None
    assert shipped["jaiSidecarPath"] is None

    result = subprocess.run(
        [sys.executable, str(BRIDGE), str(EXAMPLE)],
        capture_output=True,
        text=True,
        cwd=str(REPO),
    )
    assert result.returncode == 0, result.stderr
    assert WIKI_PATH_ENV not in result.stdout
    assert SIDECAR_PATH_ENV not in result.stdout


def test_a_path_setting_moves_the_write_and_accepts_a_dash():
    result = bridge_stdout({"jaiWikiPath": "/tmp/notes/wiki.json"})
    assert result.returncode == 0, result.stderr
    assert result.stdout == "%s=/tmp/notes/wiki.json\n" % WIKI_PATH_ENV

    for key, variable in (
        ("jaiWikiPath", WIKI_PATH_ENV),
        ("jaiSidecarPath", SIDECAR_PATH_ENV),
    ):
        off = bridge_stdout({key: "-"})
        assert off.returncode == 0, off.stderr
        assert off.stdout == f"{variable}=-\n"


@pytest.mark.parametrize("value", [True, 1, ["/tmp/wiki.json"]])
def test_a_non_string_path_is_refused_by_the_bridge(value):
    result = bridge_stdout({"jaiSidecarPath": value})
    assert result.returncode == 1
    assert "Validation Error" in result.stderr
    assert "jaiSidecarPath" in result.stderr
    assert result.stdout == ""
