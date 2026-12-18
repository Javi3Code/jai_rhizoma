"""The unified product CLI ``rhiz``: every shipped surface behind one entry.

Spec: ``odd/tasks/product-scale.md`` P1 (S1, S2, S6). The CLI is a thin,
stdlib-only wrapper over the shipped modules -- the ``ContextRetrieval``
facade, ``memory_view_export``, ``memory_backup``, ``cache_maintenance`` and
``memory_envelope`` -- so these tests pin the wrapper's contract, not the
modules' (each module keeps its own suite):

* stable JSON on stdout, errors on stderr, exit codes 0 ok / 1 runtime or
  validation error / 2 usage, and an empty stdout on every error;
* ``search``/``context`` rank the wiki's notes offline through the facade's
  keyword fallback -- no API key, no network, and the frozen result keys;
* ``export-view`` produces a ``jai-memory-view/1`` document that round-trips
  through ``memory_view_export``'s own validation;
* ``backup``/``restore`` round-trip byte-identically with checksum verification;
* ``cache stats|verify|compact|reset`` report the seeded store's shape as data;
* ``envelope merge`` reports the merge counts and can write the merged envelope;
* the CLI never prints a credential, not even one the environment carries.

Every test runs through ``main(argv)`` except the transport pins, which run
``python -m rhizoma_cli`` as a subprocess. No test touches ``~/.engram``: every
path is a ``tmp_path``, the graph sidecar is switched off, and no key is set
unless the test names it.
"""

import hashlib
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

import rhizoma_cli  # noqa: E402

from rhizoma import content_hash, save_wiki  # noqa: E402
from memory_envelope import export_envelope  # noqa: E402
from memory_view_export import SCHEMA_ID, export_graph  # noqa: E402
from stores import EmbeddingStore  # noqa: E402

# The frozen search result contract (tests/test_context_retrieval.py pins the
# same set); the degraded keyword path may add ``degraded_reason``.
FROZEN_SEARCH_KEYS = {
    "id", "title", "content", "keyword_score", "semantic_score",
    "rerank_score", "fusion_score", "hybrid_score", "provider", "tier",
}

# The environment knobs this repository reads; the CLI must behave the same
# with none of them set, so every test starts from a clean slate.
CLEAN_ENV_KEYS = (
    "NAN_API_KEY", "OPENAI_API_KEY", "NAN_BASE_URL", "OPENAI_BASE_URL",
    "NAN_PROVIDER", "JAI_CTX_PROVIDER", "JAI_CTX_MODE", "JAI_CTX_LOCAL_ONLY",
    "JAI_CTX_STRICT", "NAN_STRICT", "NAN_MEMORY_GRAPH_PATH",
    "JAI_CTX_WIKI_PATH", "JAI_CTX_SIDECAR_PATH", "NAN_INVALIDATIONS_PATH",
    "RHIZOMA_PROVIDER", "RHIZOMA_MODE", "RHIZOMA_LOCAL_ONLY",
    "RHIZOMA_STRICT", "RHIZOMA_WIKI_PATH", "RHIZOMA_SIDECAR_PATH",
    "JAI_CTX_EMBEDDING_CACHE_PATH", "NAN_EMBEDDING_CACHE_PATH",
)

NOTE_ROWS = [
    {
        "id": 1,
        "title": "Deployment",
        "content": (
            "the product ships as a zero-dependency wheel and deploys with "
            "one command on any host"
        ),
    },
    {
        "id": 2,
        "title": "Scaling",
        "content": "the scaling bench measures retrieval latency at size",
    },
]

DEPLOYMENT_CONTENT = NOTE_ROWS[0]["content"]
SCALING_CONTENT = NOTE_ROWS[1]["content"]


def _rows():
    """The wiki rows with the module's own content hashes."""
    return [
        {
            "id": row["id"],
            "title": row["title"],
            "content": row["content"],
            "content_hash": content_hash(row["content"]),
            "source_path": "",
            "created_at": "2026-01-%02dT00:00:00+00:00" % row["id"],
            "updated_at": "2026-01-%02dT00:00:00+00:00" % row["id"],
        }
        for row in NOTE_ROWS
    ]


@pytest.fixture
def isolated_env(tmp_path, monkeypatch):
    """A clean environment over a seeded wiki in ``tmp_path``."""
    for key in CLEAN_ENV_KEYS:
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("NAN_MEMORY_GRAPH_PATH", "off")
    monkeypatch.setenv(
        "JAI_CTX_SIDECAR_PATH", str(tmp_path / "provenance.json")
    )
    wiki = tmp_path / "wiki.json"
    save_wiki(str(wiki), _rows())
    monkeypatch.setenv("JAI_CTX_WIKI_PATH", str(wiki))
    return tmp_path


def _run(argv, env=None):
    """``main(argv)`` with the captured streams, as ``(code, out, err)``."""
    import io
    import contextlib

    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = rhizoma_cli.main(list(argv))
    return code, out.getvalue(), err.getvalue()


# --- usage and exit codes --------------------------------------------------


def test_help_documents_every_command_and_exit_codes(isolated_env):
    code, out, err = _run(["--help"])
    assert code == 0
    assert err == ""
    for command in (
        "search", "context", "export-view", "backup", "restore",
        "cache", "envelope",
    ):
        assert command in out
    # The documented exit codes appear in the help text itself.
    assert "0" in out and "1" in out and "2" in out


def test_no_subcommand_exits_2_with_usage(isolated_env):
    code, out, err = _run([])
    assert code == 2
    assert out == ""
    assert "usage" in err.lower()


def test_unknown_command_exits_2(isolated_env):
    code, out, err = _run(["not-a-command"])
    assert code == 2
    assert out == ""
    assert err != ""


# --- search / context: the offline keyword path -----------------------------


def test_search_offline_keyword_shape(isolated_env):
    code, out, err = _run(["search", "--query", "deployment"])
    assert code == 0
    assert err == ""
    results = json.loads(out)
    assert isinstance(results, list) and results
    for row in results:
        assert FROZEN_SEARCH_KEYS <= set(row)
        assert row["provider"] == "keyword"
        assert row["tier"] == "keyword"
        assert isinstance(row["keyword_score"], float)
    # The deployment note leads: it is the only row with lexical overlap.
    assert results[0]["id"] == 1
    assert results[0]["keyword_score"] > 0.0


def test_search_zero_overlap_abstains(isolated_env):
    code, out, err = _run(["search", "--query", "zzzqqqq"])
    assert code == 0
    assert json.loads(out) == []


def test_search_scope_must_be_json_object(isolated_env):
    code, out, err = _run(["search", "--query", "deployment", "--scope", "not-json"])
    assert code == 1
    assert out == ""
    assert "rhiz" in err


def test_context_offline_bundle(isolated_env):
    code, out, err = _run(
        ["context", "--query", "deployment", "--max-tokens", "200"]
    )
    assert code == 0
    bundle = json.loads(out)
    assert set(bundle) == {"text", "items", "dropped", "tokens_used", "max_tokens"}
    assert bundle["max_tokens"] == 200
    assert bundle["tokens_used"] <= 200
    assert bundle["text"]


def test_context_requires_max_tokens(isolated_env):
    code, out, err = _run(["context", "--query", "deployment"])
    assert code == 2
    assert out == ""


def test_search_missing_wiki_is_empty_not_an_error(tmp_path, monkeypatch):
    for key in CLEAN_ENV_KEYS:
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("NAN_MEMORY_GRAPH_PATH", "off")
    monkeypatch.setenv(
        "JAI_CTX_WIKI_PATH", str(tmp_path / "missing-wiki.json")
    )
    code, out, err = _run(["search", "--query", "deployment"])
    assert code == 0
    assert json.loads(out) == []


# --- export-view --------------------------------------------------------------


def test_export_view_demo_round_trips_through_the_crate_validator(isolated_env, tmp_path):
    target = tmp_path / "view.json"
    code, out, err = _run(["export-view", "--out", str(target), "--demo"])
    assert code == 0
    report = json.loads(out)
    assert report["out"] == str(target)
    assert report["schema"] == SCHEMA_ID
    assert report["nodes"] >= 2 and report["edges"] >= 1
    document = json.loads(target.read_text(encoding="utf-8"))
    # The document the exporter wrote must re-validate through the exporter's
    # own entry point -- the round trip the GPUI host relies on.
    graph = export_graph(document["nodes"], document["edges"])
    assert graph["schema"] == SCHEMA_ID
    assert len(graph["nodes"]) == report["nodes"]


def test_export_view_from_files(isolated_env, tmp_path):
    records = tmp_path / "records.json"
    records.write_text(
        json.dumps(
            [
                {
                    "id": "n1", "kind": "episodic", "layer": "L1",
                    "title": "First fact", "content": "the first fact",
                    "valid_from": "2026-01-01T00:00:00+00:00",
                },
                {
                    "id": "n2", "kind": "semantic", "layer": "L2",
                    "title": "Second fact", "content": "the second fact",
                    "valid_from": "2026-01-01T00:00:00+00:00",
                },
            ]
        ),
        encoding="utf-8",
    )
    relations = tmp_path / "relations.json"
    relations.write_text(
        json.dumps(
            [
                {
                    "id": "rel:n1->n2:mentions",
                    "from": "n1",
                    "to": "n2",
                    "rel": "mentions",
                    "valid_from": "2026-01-01T00:00:00+00:00",
                }
            ]
        ),
        encoding="utf-8",
    )
    target = tmp_path / "view.json"
    code, out, err = _run(
        [
            "export-view", "--out", str(target),
            "--from-file", str(records),
            "--relations-file", str(relations),
        ]
    )
    assert code == 0
    report = json.loads(out)
    assert report["nodes"] == 2 and report["edges"] == 1
    document = json.loads(target.read_text(encoding="utf-8"))
    assert document["schema"] == SCHEMA_ID


def test_export_view_requires_inputs(isolated_env, tmp_path):
    code, out, err = _run(["export-view", "--out", str(tmp_path / "view.json")])
    assert code == 2
    assert out == ""
    assert "--from-file" in err or "--demo" in err


def test_export_view_missing_file_leaves_no_output(isolated_env, tmp_path):
    target = tmp_path / "view.json"
    code, out, err = _run(
        ["export-view", "--out", str(target), "--from-file", str(tmp_path / "nope.json")]
    )
    assert code == 1
    assert out == ""
    assert "rhiz" in err
    assert not target.exists()


# --- backup / restore ---------------------------------------------------------


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def test_backup_restore_round_trip_is_byte_identical(isolated_env, tmp_path):
    source_a = tmp_path / "notes.txt"
    source_b = tmp_path / "other.txt"
    source_a.write_text("alpha sidecar bytes\n", encoding="utf-8")
    source_b.write_text("beta sidecar bytes\n", encoding="utf-8")
    bundle = tmp_path / "bundle.zip"
    code, out, err = _run(
        [
            "backup", "--out", str(bundle),
            "--created-at", "2026-01-01T00:00:00+00:00",
            str(source_a), str(source_b),
        ]
    )
    assert code == 0
    manifest = json.loads(out)
    assert manifest["bundle_version"]
    assert manifest["created_at"] == "2026-01-01T00:00:00+00:00"
    assert len(manifest["entries"]) == 2
    for entry in manifest["entries"]:
        assert entry["sha256"]
        assert entry["kind"] == "file"

    target = tmp_path / "restored"
    code, out, err = _run(["restore", str(bundle), "--target", str(target)])
    assert code == 0
    report = json.loads(out)
    assert report["restored"] == 2
    # Checksum verification: the restored bytes are the source bytes.
    assert (target / "notes.txt").read_bytes() == source_a.read_bytes()
    assert (target / "other.txt").read_bytes() == source_b.read_bytes()
    assert _sha256((target / "notes.txt").read_bytes()) == _sha256(
        source_a.read_bytes()
    )


def test_restore_refuses_existing_target_without_overwrite(isolated_env, tmp_path):
    source = tmp_path / "notes.txt"
    source.write_text("bytes\n", encoding="utf-8")
    bundle = tmp_path / "bundle.zip"
    assert _run(["backup", "--out", str(bundle), str(source)])[0] == 0
    target = tmp_path / "restored"
    target.mkdir()
    (target / "notes.txt").write_text("occupied\n", encoding="utf-8")
    code, out, err = _run(["restore", str(bundle), "--target", str(target)])
    assert code == 1
    assert out == ""
    assert (target / "notes.txt").read_text(encoding="utf-8") == "occupied\n"


def test_backup_missing_source_is_a_loud_error(isolated_env, tmp_path):
    code, out, err = _run(
        ["backup", "--out", str(tmp_path / "bundle.zip"), str(tmp_path / "nope.txt")]
    )
    assert code == 1
    assert out == ""
    assert not (tmp_path / "bundle.zip").exists()


def test_restore_missing_bundle_is_a_loud_error(isolated_env, tmp_path):
    code, out, err = _run(
        ["restore", str(tmp_path / "nope.zip"), "--target", str(tmp_path / "t")]
    )
    assert code == 1
    assert out == ""


# --- cache maintenance ---------------------------------------------------------


class _FakeProvider:
    """Deterministic local double, the same shape tests/test_cache_maintenance.py uses."""

    def name(self):
        return "fake"

    def fingerprint(self):
        return "fake:v1"

    def is_available(self):
        return True

    def embed(self, texts):
        return [
            [float(len(text)), float(sum(map(ord, text)) % 97)]
            for text in texts
        ]


def _seed_cache(tmp_path, count=5, journal_lines=0):
    """A real EmbeddingStore snapshot, plus optional journal lines."""
    cache = tmp_path / "embeddings.json"
    provider = _FakeProvider()
    texts = [f"doc-{i}" for i in range(count)]
    store = EmbeddingStore(str(cache), journal_from_entries=count)
    store.vectors(provider, texts)
    for i in range(journal_lines):
        key = hashlib.sha256(
            f"{provider.fingerprint()}:extra-{i}".encode("utf-8")
        ).hexdigest()
        with open(str(cache) + ".journal", "a", encoding="utf-8") as fh:
            fh.write(
                json.dumps({"k": key, "v": [float(i), 1.0]}, separators=(",", ":"))
                + "\n"
            )
    return cache


def test_cache_stats_reports_the_seeded_shape(isolated_env, tmp_path):
    cache = _seed_cache(tmp_path, count=5)
    code, out, err = _run(["cache", "stats", str(cache)])
    assert code == 0
    stats = json.loads(out)
    assert stats["snapshot_entries"] == 5
    assert stats["snapshot_status"] == "ok"
    assert stats["journal_present"] is False
    assert stats["dims"] == [2]


def test_cache_verify_then_compact_then_reset(isolated_env, tmp_path):
    cache = _seed_cache(tmp_path, count=5, journal_lines=2)
    code, out, err = _run(["cache", "verify", str(cache)])
    assert code == 0
    report = json.loads(out)
    assert report["valid"] is True
    assert report["entries"] == 7  # 5 snapshot + 2 valid journal records

    code, out, err = _run(["cache", "compact", str(cache)])
    assert code == 0
    compacted = json.loads(out)
    assert compacted["journal_lines_folded"] == 2
    assert compacted["entries_after"] == 7
    assert compacted["journal_removed"] is True

    backup = tmp_path / "cache-backup.json"
    code, out, err = _run(
        ["cache", "reset", str(cache), "--backup", str(backup)]
    )
    assert code == 0
    reset = json.loads(out)
    assert reset["backup_path"] == str(backup)
    assert backup.exists()
    assert not cache.exists()


def test_cache_reset_without_files_is_a_loud_error(isolated_env, tmp_path):
    code, out, err = _run(["cache", "reset", str(tmp_path / "absent.json")])
    assert code == 1
    assert out == ""


# --- envelope merge -------------------------------------------------------------


def _write_envelope(path, agent, records, created_at="2026-01-01T00:00:00+00:00"):
    envelope = export_envelope(records, (), agent=agent, created_at=created_at)
    from memory_envelope import envelope_to_json

    path.write_text(envelope_to_json(envelope), encoding="utf-8")
    return path


def test_envelope_merge_counts_and_out(isolated_env, tmp_path):
    local = _write_envelope(
        tmp_path / "local.json", "agent-a",
        [{"id": "rec-1", "title": "First", "content": "the first record"}],
    )
    incoming = _write_envelope(
        tmp_path / "incoming.json", "agent-b",
        [
            # identical to local: already present
            {"id": "rec-1", "title": "First", "content": "the first record"},
            # new id: added
            {"id": "rec-2", "title": "Second", "content": "the second record"},
        ],
    )
    merged_out = tmp_path / "merged.json"
    code, out, err = _run(
        [
            "envelope", "merge", str(local), str(incoming),
            "--out", str(merged_out),
        ]
    )
    assert code == 0
    report = json.loads(out)
    assert report["added_records"] == 1
    assert report["already_present_records"] == 1
    assert report["conflicting_records"] == 0
    assert report["out"] == str(merged_out)
    merged = json.loads(merged_out.read_text(encoding="utf-8"))
    assert merged["envelope_version"] == 1
    assert merged["agent"] == "agent-a"
    assert len(merged["records"]) == 2


def test_envelope_merge_conflict_keeps_local_and_reports_incoming(isolated_env, tmp_path):
    local = _write_envelope(
        tmp_path / "local.json", "agent-a",
        [{"id": "rec-1", "title": "First", "content": "local content"}],
    )
    incoming = _write_envelope(
        tmp_path / "incoming.json", "agent-b",
        [{"id": "rec-1", "title": "First", "content": "incoming content"}],
    )
    code, out, err = _run(["envelope", "merge", str(local), str(incoming)])
    assert code == 0
    report = json.loads(out)
    assert report["conflicting_records"] == 1
    assert report["added_records"] == 0
    assert report["conflicts"][0]["incoming"]["content"] == "incoming content"


def test_envelope_merge_bad_json_is_a_loud_error(isolated_env, tmp_path):
    bad = tmp_path / "bad.json"
    bad.write_text("{not json", encoding="utf-8")
    good = _write_envelope(
        tmp_path / "local.json", "agent-a",
        [{"id": "rec-1", "title": "First", "content": "x"}],
    )
    code, out, err = _run(["envelope", "merge", str(good), str(bad)])
    assert code == 1
    assert out == ""
    assert "rhiz" in err


# --- the credential rule --------------------------------------------------------


def test_search_never_prints_a_credential(isolated_env, monkeypatch):
    sentinel = "SENTINEL-CREDENTIAL-DO-NOT-PRINT"
    monkeypatch.setenv("NAN_API_KEY", sentinel)
    # Local-only mode refuses the credential on the remote default before any
    # provider exists, so the run stays offline and keyword-ranked.
    monkeypatch.setenv("JAI_CTX_LOCAL_ONLY", "1")
    code, out, err = _run(["search", "--query", "deployment"])
    assert code == 0
    assert sentinel not in out
    assert sentinel not in err
    lowered = out.lower()
    for word in ("api_key", "bearer", "credential", "sentinel"):
        assert word not in lowered


# --- the transport: python -m rhizoma_cli --------------------------------------------


def _subprocess_env():
    env = {key: value for key, value in os.environ.items() if key not in CLEAN_ENV_KEYS}
    env["PYTHONPATH"] = str(SRC)
    env["NAN_MEMORY_GRAPH_PATH"] = "off"
    return env


def test_module_transport_help(isolated_env):
    proc = subprocess.run(
        [sys.executable, "-m", "rhizoma_cli", "--help"],
        capture_output=True, text=True, env=_subprocess_env(), cwd=str(REPO),
    )
    assert proc.returncode == 0
    assert "search" in proc.stdout


def test_module_transport_search_offline(isolated_env):
    env = _subprocess_env()
    env["JAI_CTX_WIKI_PATH"] = str(isolated_env / "wiki.json")
    env["JAI_CTX_SIDECAR_PATH"] = str(isolated_env / "provenance.json")
    proc = subprocess.run(
        [sys.executable, "-m", "rhizoma_cli", "search", "--query", "deployment"],
        capture_output=True, text=True, env=env, cwd=str(REPO),
    )
    assert proc.returncode == 0
    results = json.loads(proc.stdout)
    assert results and results[0]["id"] == 1
    assert proc.stderr == ""