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
import sqlite3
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
from provider_config import is_local_endpoint, local_only_rejection  # noqa: E402
from rhizoma_core import SmartRetrieval  # noqa: E402
from stores import EmbeddingStore, RerankStore  # noqa: E402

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
    # The doctor/init surface reads the full provider chain and the settings
    # overrides: every test starts with none of them set (E2).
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
    # The capability-resolution surface (product-evolution E7): every test
    # starts with no tool switch, no session narrowing and no workspace
    # override set.
    "RHIZOMA_WORKSPACE", "RHIZOMA_TOOL_DENY",
    "RHIZOMA_ENABLE_SMART_SEARCH", "RHIZOMA_ENABLE_FIND_RELATED",
    "RHIZOMA_ENABLE_BUILD_CONTEXT", "RHIZOMA_ENABLE_PROSPECTIVE_DUE",
    "RHIZOMA_ENABLE_TRANSACTIVE_WHO_KNOWS", "RHIZOMA_ENABLE_SCHEMA_DERIVE",
    "JAI_CTX_ENABLE_SMART_SEARCH", "JAI_CTX_ENABLE_FIND_RELATED",
    "JAI_CTX_ENABLE_BUILD_CONTEXT", "JAI_CTX_ENABLE_PROSPECTIVE_DUE",
    "JAI_CTX_ENABLE_TRANSACTIVE_WHO_KNOWS", "JAI_CTX_ENABLE_SCHEMA_DERIVE",
    # The candidate-expansion surface (product-evolution E3b): every test
    # starts with the capability off and no corpus/expansion knob set.
    "RHIZOMA_CANDIDATE_EXPANSION", "RHIZOMA_EXPANSION_POOL",
    "RHIZOMA_EXPANSION_LIMIT", "NAN_ENGRAM_DB",
    # The standalone surface (audit-v020 S4): every test starts with no
    # standalone store configured, so the wiki path stays the default and the
    # host environment never decides what these tests resolve.
    "RHIZOMA_LOCAL_STORE_PATH",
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
    """A clean environment over a seeded wiki in ``tmp_path``.

    HOME points at a temporary directory, so the global settings chain (which
    the CLI reads for the standalone keys, audit-v020 S4) finds nothing and the
    real user config never decides what these tests resolve.
    """
    for key in CLEAN_ENV_KEYS:
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("HOME", str(tmp_path / "cli-home"))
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
        "search", "context", "remember", "export-view", "backup", "restore",
        "cache", "envelope", "doctor", "init", "capabilities",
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


def _subprocess_env(isolated_env):
    env = {key: value for key, value in os.environ.items() if key not in CLEAN_ENV_KEYS}
    env["PYTHONPATH"] = str(SRC)
    env["NAN_MEMORY_GRAPH_PATH"] = "off"
    # The same HOME isolation as the in-process fixture: the subprocess CLI
    # reads the settings chain for the standalone keys, and the host's real
    # config must never decide.
    env["HOME"] = str(isolated_env / "cli-home")
    return env


def test_module_transport_help(isolated_env):
    proc = subprocess.run(
        [sys.executable, "-m", "rhizoma_cli", "--help"],
        capture_output=True, text=True, env=_subprocess_env(isolated_env), cwd=str(REPO),
    )
    assert proc.returncode == 0
    assert "search" in proc.stdout


def test_module_transport_search_offline(isolated_env):
    env = _subprocess_env(isolated_env)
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

# --- doctor / init: the local-first bootstrap (feature product-evolution, E2) ---

# The loopback server and embeddings model the shipped example preset points
# at (pi/rhizoma/settings.example.json): ``rhiz init``'s defaults.
LOOPBACK_PRESET_URL = "http://127.0.0.1:8082/v1"
LOOPBACK_PRESET_MODEL = "Qwen3-Embedding-8B-4bit-DWQ"

# The shipped example's exact key list and order: a preset edit may move values
# between loopback and remote, never add, remove or reorder a key. The list
# carries the audit-2026-12 S2 addition -- `localOnly` after `maxRetries`, the
# Local-First guard the shipped preset sets -- and the audit-2026-12 S4
# addition -- `localStorePath` after `useEngramCandidates`, the standalone
# LocalStore path the preset exposes as null -- and the audit-2026-12 S3
# addition -- `modelPlacement` and `outputGuardrail` after `engramBound`, the
# two capability switches the shipped preset exposes as null -- so the pin
# still refuses any other key move.
EXAMPLE_KEY_ORDER = [
    "enabled", "transport", "repoRoot", "enableSmartSearch", "enableFindRelated",
    "provider", "fusion", "rerankDepth", "topK", "cachePath", "rerankCachePath",
    "engramDb", "useEngramCandidates", "localStorePath",
    # The gaia caretaker family (gaia.md G2), null: the caretaker ships off
    # and unprovisioned, and `null` emits nothing.
    "gaiaEnabled", "gaiaStorePath", "gaiaStateDir", "gaiaBatchSize",
    "gaiaMaxStateBytes", "gaiaAgentModel", "gaiaAgentBaseUrl",
    "telemetryPath",
    "telemetryMaxBytes", "timeoutSeconds", "maxRetries", "localOnly",
    # The keyword-index opt-in (P3b), null: the shipped default is off and
    # `null` emits nothing.
    "keywordIndex",
    # The Engram bound opt-in (s6-backlog T1/S4), null: the shipped default
    # is off and `null` emits nothing.
    "engramBound",
    # The two capability switches (audit-2026-12 S3), null: the shipped
    # default is off and `null` emits nothing.
    "modelPlacement", "outputGuardrail",
    "embedBaseUrl", "embedModel", "embedInstruction", "embedMaxChars",
    "rerankBaseUrl", "rerankModel", "reviewMode", "rhizomaMode",
    "jaiContextMode", "jaiWikiPath", "jaiSidecarPath",
]


def test_doctor_no_probe_reports_the_local_first_shape(isolated_env):
    code, out, err = _run(["doctor", "--no-probe"])
    assert code == 0
    assert err == ""
    report = json.loads(out)
    # audit-v020 S4: the report carries the standalone LocalStore section
    # between the endpoint sections and the verdict.
    assert list(report) == [
        "provider", "local_only", "settings_local_only", "settings_source",
        "embed", "rerank", "local_store", "ok", "issues",
    ]
    assert report["provider"] == "auto"
    assert report["local_only"] is False
    # No settings file in the isolated env: nothing requested informationally.
    assert report["settings_local_only"] is False
    # The shipped CLI never reads the settings file chain for its provider
    # configuration: the report says so honestly instead of inventing a source.
    assert report["settings_source"] == "env"
    for capability, default_model in (("embed", "qwen3-embedding"), ("rerank", "rerank")):
        endpoint = report[capability]
        assert list(endpoint) == ["base_url", "model", "loopback", "reachable", "detail"]
        assert endpoint["base_url"] == "https://api.nan.builders/v1"
        assert endpoint["model"] == default_model
        assert endpoint["loopback"] is False
        assert endpoint["reachable"] is None
        assert "no-probe" in endpoint["detail"]
    # No standalone store configured: the section reports that as data.
    store = report["local_store"]
    assert list(store) == [
        "configured", "path", "source", "available", "observations",
        "schema_version", "detail",
    ]
    assert store["configured"] is False
    assert store["path"] is None
    assert store["source"] is None
    assert store["available"] is None
    assert store["observations"] is None
    assert store["schema_version"] is None
    assert store["detail"]
    assert report["ok"] is True
    assert any("settings file chain" in issue for issue in report["issues"])


def test_doctor_loopback_classification(isolated_env, monkeypatch):
    monkeypatch.setenv("RHIZOMA_EMBED_BASE_URL", "http://127.0.0.1:8082/v1")
    monkeypatch.setenv("RHIZOMA_RERANK_BASE_URL", "http://[::1]:9000/v1")
    code, out, err = _run(["doctor", "--no-probe"])
    assert code == 0
    report = json.loads(out)
    assert report["embed"]["loopback"] is True
    assert report["rerank"]["loopback"] is True
    monkeypatch.setenv("RHIZOMA_RERANK_BASE_URL", "http://localhost:9000/v1")
    code, out, err = _run(["doctor", "--no-probe"])
    report = json.loads(out)
    assert report["rerank"]["loopback"] is True
    monkeypatch.setenv("RHIZOMA_EMBED_BASE_URL", "https://api.nan.builders/v1")
    code, out, err = _run(["doctor", "--no-probe"])
    report = json.loads(out)
    assert report["embed"]["loopback"] is False
    # Local-only off: a remote endpoint is reported, not a failure.
    assert report["ok"] is True


def test_doctor_local_only_rejection_is_the_shipped_message(isolated_env, monkeypatch):
    monkeypatch.setenv("RHIZOMA_LOCAL_ONLY", "1")
    monkeypatch.setenv("RHIZOMA_EMBED_BASE_URL", "https://api.nan.builders/v1")
    code, out, err = _run(["doctor", "--no-probe"])
    assert code == 1
    expected = local_only_rejection(
        "embed", "embed_base_url", "https://api.nan.builders/v1",
        "set by RHIZOMA_EMBED_BASE_URL", "RHIZOMA_EMBED_BASE_URL",
    )
    # S9: stderr carries the exact ``local_only_rejection`` text, verbatim.
    assert err == expected + "\n"
    report = json.loads(out)
    assert report["ok"] is False
    assert report["local_only"] is True
    assert expected in report["issues"]


def test_doctor_local_only_refuses_the_unconfigured_default_too(isolated_env, monkeypatch):
    monkeypatch.setenv("RHIZOMA_LOCAL_ONLY", "1")
    code, out, err = _run(["doctor", "--no-probe"])
    assert code == 1
    # The resolution guard stays silent here (no credential on the remote
    # default), so the report's own rule fires: both endpoints sit on the
    # non-loopback default.
    assert err.startswith("local-only mode (RHIZOMA_LOCAL_ONLY)")
    assert "requires a loopback endpoint for embed" in err
    assert "requires a loopback endpoint for rerank" in err
    report = json.loads(out)
    assert report["ok"] is False


def test_doctor_local_only_with_loopback_endpoints_is_ok(isolated_env, monkeypatch):
    monkeypatch.setenv("RHIZOMA_LOCAL_ONLY", "1")
    monkeypatch.setenv("RHIZOMA_EMBED_BASE_URL", LOOPBACK_PRESET_URL)
    monkeypatch.setenv("RHIZOMA_RERANK_BASE_URL", "http://localhost:9000/v1")
    code, out, err = _run(["doctor", "--no-probe"])
    assert code == 0
    report = json.loads(out)
    assert report["ok"] is True
    assert report["local_only"] is True


def test_doctor_probe_failure_is_a_report_never_a_crash(isolated_env, monkeypatch):
    # Closed loopback ports: the probe fails without any external network.
    monkeypatch.setenv("RHIZOMA_EMBED_BASE_URL", "http://127.0.0.1:1/v1")
    monkeypatch.setenv("RHIZOMA_RERANK_BASE_URL", "http://127.0.0.1:2/v1")
    sentinel = "SENTINEL-CREDENTIAL-DO-NOT-PRINT"
    monkeypatch.setenv("NAN_API_KEY", sentinel)
    code, out, err = _run(["doctor"])
    # The exit rule is the local-only one; a probe failure is data, not failure.
    assert code == 0
    report = json.loads(out)
    for capability in ("embed", "rerank"):
        assert report[capability]["reachable"] is False
        assert report[capability]["detail"].startswith("probe:")
    assert report["ok"] is True
    # The configured key never appears in stdout or stderr, even while probing.
    assert sentinel not in out
    assert sentinel not in err


def test_doctor_no_probe_skips_the_network(isolated_env, monkeypatch):
    monkeypatch.setenv("RHIZOMA_EMBED_BASE_URL", "http://127.0.0.1:1/v1")
    code, out, err = _run(["doctor", "--no-probe"])
    assert code == 0
    report = json.loads(out)
    assert report["embed"]["reachable"] is None


def test_init_writes_the_local_first_settings_file(isolated_env, tmp_path):
    target = tmp_path / "rhizoma.json"
    code, out, err = _run(["init", "--path", str(target)])
    assert code == 0
    assert err == ""
    report = json.loads(out)
    assert list(report) == ["path", "embed", "rerank", "local_only"]
    assert report["path"] == str(target)
    assert report["embed"] == {"base_url": LOOPBACK_PRESET_URL, "model": LOOPBACK_PRESET_MODEL}
    # No rerank model name ships in the repository: init writes null, never an
    # invented one, and says so by the null itself.
    assert report["rerank"] == {"base_url": LOOPBACK_PRESET_URL, "model": None}
    assert report["local_only"] is False
    document = json.loads(target.read_text(encoding="utf-8"))
    assert list(document) == ["embedBaseUrl", "embedModel", "rerankBaseUrl", "rerankModel"]
    assert document["embedBaseUrl"] == LOOPBACK_PRESET_URL
    assert document["embedModel"] == LOOPBACK_PRESET_MODEL
    assert document["rerankBaseUrl"] == LOOPBACK_PRESET_URL
    assert document["rerankModel"] is None
    assert is_local_endpoint(document["embedBaseUrl"])
    assert is_local_endpoint(document["rerankBaseUrl"])


def test_init_flags_override_every_default(isolated_env, tmp_path):
    target = tmp_path / "rhizoma.json"
    code, out, err = _run(
        [
            "init", "--path", str(target),
            "--embed-url", "http://localhost:9000/v1",
            "--rerank-url", "http://[::1]:9000/v1",
            "--embed-model", "embed-model-x",
            "--rerank-model", "rerank-model-x",
        ]
    )
    assert code == 0
    document = json.loads(target.read_text(encoding="utf-8"))
    assert document["embedBaseUrl"] == "http://localhost:9000/v1"
    assert document["rerankBaseUrl"] == "http://[::1]:9000/v1"
    assert document["embedModel"] == "embed-model-x"
    assert document["rerankModel"] == "rerank-model-x"


def test_init_refuses_to_overwrite_without_force(isolated_env, tmp_path):
    target = tmp_path / "rhizoma.json"
    sentinel = '{"cachePath": "keep-me", "topK": 7}\n'
    target.write_text(sentinel, encoding="utf-8")
    code, out, err = _run(["init", "--path", str(target)])
    assert code == 1
    assert out == ""
    # The one message the task pins verbatim: it starts with this text and
    # names the path.
    assert err.startswith("settings file already exists:")
    assert str(target) in err
    # The refusal leaves the existing file byte-unchanged.
    assert target.read_text(encoding="utf-8") == sentinel


def test_init_force_overwrites_with_only_the_owned_keys(isolated_env, tmp_path):
    target = tmp_path / "rhizoma.json"
    target.write_text('{"cachePath": "keep-me", "topK": 7}\n', encoding="utf-8")
    code, out, err = _run(["init", "--path", str(target), "--force"])
    assert code == 0
    document = json.loads(target.read_text(encoding="utf-8"))
    # The overwrite writes only the keys the command owns: nothing is copied
    # from the existing file, credential or otherwise.
    assert list(document) == ["embedBaseUrl", "embedModel", "rerankBaseUrl", "rerankModel"]
    assert "cachePath" not in document


def test_init_refuses_a_remote_endpoint_under_local_only(isolated_env, tmp_path, monkeypatch):
    monkeypatch.setenv("RHIZOMA_LOCAL_ONLY", "1")
    target = tmp_path / "rhizoma.json"
    code, out, err = _run(
        ["init", "--path", str(target), "--embed-url", "https://api.nan.builders/v1"]
    )
    assert code == 1
    assert out == ""
    assert "local-only mode (RHIZOMA_LOCAL_ONLY) requires a loopback endpoint for embed" in err
    # Refusal before any byte is written.
    assert not target.exists()


def test_init_under_local_only_writes_loopback(isolated_env, tmp_path, monkeypatch):
    monkeypatch.setenv("RHIZOMA_LOCAL_ONLY", "1")
    target = tmp_path / "rhizoma.json"
    code, out, err = _run(["init", "--path", str(target)])
    assert code == 0
    report = json.loads(out)
    assert report["local_only"] is True
    assert report["embed"]["base_url"] == LOOPBACK_PRESET_URL
    assert report["rerank"]["base_url"] == LOOPBACK_PRESET_URL


def test_init_local_only_flag_writes_the_durable_key(isolated_env, tmp_path):
    # S2 (audit backlog B1): the flag makes the guarantee durable for the
    # written configuration through the settings chain's own ``localOnly``
    # key -- the bridge maps it to ``RHIZOMA_LOCAL_ONLY``, so every process
    # that reads the file re-activates the guard. No new env family.
    target = tmp_path / "rhizoma.json"
    code, out, err = _run(["init", "--path", str(target), "--local-only"])
    assert code == 0
    assert err == ""
    report = json.loads(out)
    assert report["local_only"] is True
    document = json.loads(target.read_text(encoding="utf-8"))
    # The audit-2026-12 S4 addition: ``localStorePath`` joins ``localOnly`` so
    # the --local-only file is a coherent standalone-capable config -- the bridge
    # maps it to ``RHIZOMA_LOCAL_STORE_PATH``, naming where a standalone
    # deployment keeps its LocalStore. The pin still refuses any other key move.
    assert list(document) == [
        "embedBaseUrl", "embedModel", "rerankBaseUrl", "rerankModel", "localOnly",
        "localStorePath",
    ]
    assert document["localOnly"] is True
    assert document["localStorePath"]
    assert is_local_endpoint(document["embedBaseUrl"])
    assert is_local_endpoint(document["rerankBaseUrl"])
    # Durable through the shipped settings chain itself: the bridge turns the
    # written file into the guard's environment variable.
    bridge = subprocess.run(
        [
            sys.executable,
            str(REPO / "tools" / "settings" / "settings_bridge.py"),
            str(target),
        ],
        capture_output=True, text=True, cwd=str(REPO),
    )
    assert bridge.returncode == 0
    assert "RHIZOMA_LOCAL_ONLY=true" in bridge.stdout.splitlines()


def test_init_local_only_flag_refuses_non_loopback_embed(isolated_env, tmp_path):
    # The flag alone turns the guard on for this invocation, with no
    # RHIZOMA_LOCAL_ONLY in the environment: a non-loopback embed endpoint is
    # refused with the shipped guard's message, before any byte is written.
    target = tmp_path / "rhizoma.json"
    code, out, err = _run(
        [
            "init", "--path", str(target), "--local-only",
            "--embed-url", "https://api.nan.builders/v1",
        ]
    )
    assert code == 1
    assert out == ""
    assert (
        "local-only mode (RHIZOMA_LOCAL_ONLY) requires a loopback endpoint "
        "for embed"
    ) in err
    assert not target.exists()


def test_init_local_only_flag_refuses_non_loopback_rerank(isolated_env, tmp_path):
    target = tmp_path / "rhizoma.json"
    code, out, err = _run(
        [
            "init", "--path", str(target), "--local-only",
            "--rerank-url", "https://api.nan.builders/v1",
        ]
    )
    assert code == 1
    assert out == ""
    assert (
        "local-only mode (RHIZOMA_LOCAL_ONLY) requires a loopback endpoint "
        "for rerank"
    ) in err
    assert not target.exists()


def test_init_local_only_flag_accepts_loopback_variants(isolated_env, tmp_path):
    target = tmp_path / "rhizoma.json"
    code, out, err = _run(
        [
            "init", "--path", str(target), "--local-only",
            "--embed-url", "http://localhost:9000/v1",
            "--rerank-url", "http://[::1]:9000/v1",
        ]
    )
    assert code == 0
    assert err == ""
    document = json.loads(target.read_text(encoding="utf-8"))
    assert document["embedBaseUrl"] == "http://localhost:9000/v1"
    assert document["rerankBaseUrl"] == "http://[::1]:9000/v1"
    assert document["localOnly"] is True


def test_init_help_documents_the_local_only_flag(isolated_env):
    code, out, err = _run(["init", "--help"])
    assert code == 0
    assert "--local-only" in out


def test_init_default_path_follows_the_settings_chain(isolated_env, tmp_path, monkeypatch):
    # The shipped product reads the RHIZOMA_SETTINGS override first, then the
    # legacy override, then ~/.pi/agent/rhizoma.json: init without --path
    # writes the file the product would read first (never the bundled example).
    override = tmp_path / "rhizoma.json"
    monkeypatch.setenv("RHIZOMA_SETTINGS", str(override))
    code, out, err = _run(["init"])
    assert code == 0
    assert json.loads(out)["path"] == str(override)
    assert override.exists()

    legacy = tmp_path / "legacy.json"
    monkeypatch.setenv("RHIZOMA_SETTINGS", "")
    monkeypatch.setenv("SMART_RETRIEVAL_SETTINGS", str(legacy))
    code, out, err = _run(["init"])
    assert code == 0
    assert json.loads(out)["path"] == str(legacy)
    assert legacy.exists()


def test_init_atomic_write_leaves_only_the_target_file(isolated_env, tmp_path):
    holder = tmp_path / "settings"
    target = holder / "rhizoma.json"
    code, out, err = _run(["init", "--path", str(target)])
    assert code == 0
    assert target.is_file()
    # The temp file is replaced, never left beside the settings file.
    assert sorted(p.name for p in holder.iterdir()) == ["rhizoma.json"]


def test_shipped_example_is_valid_json_with_loopback_only_urls_and_unchanged_keys():
    example = REPO / "pi" / "rhizoma" / "settings.example.json"
    document = json.loads(example.read_text(encoding="utf-8"))
    assert list(document) == EXAMPLE_KEY_ORDER
    for key in ("embedBaseUrl", "rerankBaseUrl"):
        value = document[key]
        if value is not None:
            assert is_local_endpoint(value), f"{key} must be loopback, got {value!r}"


def test_module_transport_doctor_no_probe(isolated_env):
    env = _subprocess_env(isolated_env)
    env["RHIZOMA_EMBED_BASE_URL"] = LOOPBACK_PRESET_URL
    proc = subprocess.run(
        [sys.executable, "-m", "rhizoma_cli", "doctor", "--no-probe"],
        capture_output=True, text=True, env=env, cwd=str(REPO),
    )
    assert proc.returncode == 0
    report = json.loads(proc.stdout)
    assert report["embed"]["loopback"] is True
    assert report["embed"]["reachable"] is None
    assert proc.stderr == ""


# --- capabilities: the machine envelope readout (product-evolution E7) ---

# The six published tools, in declaration order, and the catalogue's one
# capability switch: the envelope's capabilities list carries both kinds.
CAPABILITY_TOOL_ORDER = [
    "smart_search",
    "find_related",
    "build_context",
    "prospective_due",
    "transactive_who_knows",
    "schema_derive",
]


def _isolated_home(tmp_path, monkeypatch):
    """A temporary HOME with no settings files: the global chain finds nothing."""
    home = tmp_path / "capabilities-home"
    monkeypatch.setenv("HOME", str(home))
    return home


def test_capabilities_envelope_with_no_configuration(isolated_env, tmp_path, monkeypatch):
    """The stable-key envelope, in the documented key order, with every tool
    published by default and the local-only switch off."""
    import capabilities

    home = _isolated_home(tmp_path, monkeypatch)
    workspace = tmp_path / "ws"
    workspace.mkdir()
    monkeypatch.chdir(workspace)
    code, out, err = _run(["capabilities"])
    assert code == 0
    assert err == ""
    envelope = json.loads(out)
    assert list(envelope) == [
        "kind", "contract_fingerprint", "scope", "capabilities", "denied",
        "tools_published", "exit_codes", "limits", "offline",
    ]
    assert envelope["kind"] == "rhizoma.capabilities"
    assert envelope["contract_fingerprint"] == capabilities.contract_fingerprint()
    assert envelope["scope"]["workspace_root"] == str(workspace)
    globals_ = [f for f in envelope["scope"]["files_considered"] if f["kind"] == "global"]
    assert [f["path"] for f in globals_] == [
        str(home / ".pi" / "agent" / "rhizoma.json"),
        str(home / ".pi" / "agent" / "jai-context-retrieval.json"),
        str(home / ".pi" / "agent" / "smart-retrieval.json"),
    ]
    assert all(f["existed"] is False for f in globals_)
    names = [entry["name"] for entry in envelope["capabilities"]]
    assert names == sorted(names)
    assert len(names) == 10  # the six tools plus the four capability switches
    assert "local_only" in names
    assert "candidate_expansion" in names
    assert "model_placement" in names
    assert "output_guardrail" in names
    for entry in envelope["capabilities"]:
        assert list(entry) == [
            "name", "kind", "enabled", "source", "source_path", "subsumes",
        ]
        assert entry["source"] in {"global", "workspace", "env", "session", "default"}
    tools = [e for e in envelope["capabilities"] if e["kind"] == "tool"]
    assert [e["name"] for e in tools] == sorted(CAPABILITY_TOOL_ORDER)
    for entry in tools:
        assert entry["enabled"] is True
        assert entry["source"] == "default"
        assert entry["source_path"] is None
    local_only = [e for e in envelope["capabilities"] if e["name"] == "local_only"][0]
    assert local_only["kind"] == "capability"
    assert local_only["enabled"] is False
    assert envelope["denied"] == []
    assert envelope["tools_published"] == CAPABILITY_TOOL_ORDER
    assert envelope["exit_codes"] == {"ok": 0, "error": 1, "usage": 2}
    assert envelope["limits"]
    assert all(isinstance(limit, str) and limit for limit in envelope["limits"])
    assert envelope["offline"] is False


def test_capabilities_envelope_declares_subsumption_for_model_placement(isolated_env, tmp_path, monkeypatch):
    """E12/S21: the envelope carries the manifest-declared subsumption for
    ``model_placement`` -- the deterministic placement rule tokens it replaces
    when active -- and an empty list for every other entry. Subsumption is a
    declaration, never a permission grant: it changes nothing about what is
    published."""
    import capabilities

    home = _isolated_home(tmp_path, monkeypatch)
    workspace = tmp_path / "ws"
    workspace.mkdir()
    code, out, err = _run(["capabilities"])
    assert code == 0
    envelope = json.loads(out)
    model_placement = [
        e for e in envelope["capabilities"] if e["name"] == "model_placement"
    ][0]
    assert model_placement["kind"] == "capability"
    assert model_placement["enabled"] is False  # the documented default
    assert model_placement["subsumes"] == list(capabilities.MODEL_PLACEMENT_SUBSUMES)
    for entry in envelope["capabilities"]:
        if entry["name"] != "model_placement":
            assert entry["subsumes"] == []
    # The readout still only reports what is offered: all six tools published.
    assert envelope["tools_published"] == CAPABILITY_TOOL_ORDER


def test_capabilities_is_read_only_and_writes_nothing(isolated_env, tmp_path, monkeypatch):
    home = _isolated_home(tmp_path, monkeypatch)
    workspace = tmp_path / "ws"
    workspace.mkdir()
    code, out, err = _run(["capabilities", "--workspace", str(workspace)])
    assert code == 0
    # The readout decides what is offered and never grants anything: it writes
    # no file, anywhere.
    assert list(workspace.iterdir()) == []
    assert not home.exists() or list(home.iterdir()) == []


def test_capabilities_workspace_flag_reads_the_workspace_file(isolated_env, tmp_path, monkeypatch):
    import capabilities

    home = _isolated_home(tmp_path, monkeypatch)
    workspace = tmp_path / "ws"
    workspace.mkdir()
    rule = workspace / ".rhizoma.json"
    document = {"enableSmartSearch": False, "localOnly": True}
    rule.write_text(json.dumps(document), encoding="utf-8")
    code, out, err = _run(["capabilities", "--workspace", str(workspace)])
    assert code == 0
    envelope = json.loads(out)
    assert envelope["scope"]["workspace_root"] == str(workspace)
    smart = [e for e in envelope["capabilities"] if e["name"] == "smart_search"][0]
    assert smart["enabled"] is False
    assert smart["source"] == "workspace"
    assert smart["source_path"] == str(rule)
    assert envelope["offline"] is True
    assert "smart_search" not in envelope["tools_published"]
    assert envelope["tools_published"] == [
        "find_related", "build_context", "prospective_due",
        "transactive_who_knows", "schema_derive",
    ]
    # The readout never edits the stored rule.
    assert json.loads(rule.read_text(encoding="utf-8")) == document


def test_capabilities_session_deny_is_reported(isolated_env, tmp_path, monkeypatch):
    home = _isolated_home(tmp_path, monkeypatch)
    workspace = tmp_path / "ws"
    workspace.mkdir()
    monkeypatch.setenv("RHIZOMA_TOOL_DENY", "schema_derive")
    code, out, err = _run(["capabilities", "--workspace", str(workspace)])
    assert code == 0
    envelope = json.loads(out)
    assert envelope["denied"] == ["schema_derive"]
    assert "schema_derive" not in envelope["tools_published"]
    assert len(envelope["tools_published"]) == 5
    entry = [e for e in envelope["capabilities"] if e["name"] == "schema_derive"][0]
    assert entry["enabled"] is False
    assert entry["source"] == "session"
    assert entry["source_path"] == "RHIZOMA_TOOL_DENY"


def test_capabilities_malformed_workspace_file_exits_1(isolated_env, tmp_path, monkeypatch):
    home = _isolated_home(tmp_path, monkeypatch)
    workspace = tmp_path / "ws"
    workspace.mkdir()
    bad = workspace / ".rhizoma.json"
    bad.write_text("{not json", encoding="utf-8")
    code, out, err = _run(["capabilities", "--workspace", str(workspace)])
    assert code == 1
    assert out == ""
    assert err.startswith("rhiz: malformed capabilities settings file")
    assert str(bad) in err


def test_capabilities_malformed_global_file_exits_1(isolated_env, tmp_path, monkeypatch):
    home = _isolated_home(tmp_path, monkeypatch)
    agent = home / ".pi" / "agent"
    agent.mkdir(parents=True)
    bad = agent / "rhizoma.json"
    bad.write_text("[1, 2, 3]", encoding="utf-8")  # valid JSON, wrong shape
    workspace = tmp_path / "ws"
    workspace.mkdir()
    code, out, err = _run(["capabilities", "--workspace", str(workspace)])
    assert code == 1
    assert out == ""
    assert err.startswith("rhiz: malformed capabilities settings file")
    assert str(bad) in err


def test_capabilities_fingerprint_is_stable_across_runs(isolated_env, tmp_path, monkeypatch):
    import capabilities

    home = _isolated_home(tmp_path, monkeypatch)
    workspace = tmp_path / "ws"
    workspace.mkdir()
    first = json.loads(_run(["capabilities", "--workspace", str(workspace)])[1])
    second = json.loads(_run(["capabilities", "--workspace", str(workspace)])[1])
    assert first["contract_fingerprint"] == second["contract_fingerprint"]
    assert first["contract_fingerprint"] == capabilities.contract_fingerprint()


def test_capabilities_limits_state_the_documented_limits(isolated_env, tmp_path, monkeypatch):
    home = _isolated_home(tmp_path, monkeypatch)
    workspace = tmp_path / "ws"
    workspace.mkdir()
    envelope = json.loads(_run(["capabilities", "--workspace", str(workspace)])[1])
    joined = " ".join(envelope["limits"])
    assert "per process" in joined
    assert "never grants" in joined
    assert "never edits" in joined


def test_module_transport_capabilities(isolated_env):
    env = _subprocess_env(isolated_env)
    env["HOME"] = str(isolated_env / "capabilities-home")
    workspace = isolated_env / "cap-ws"
    workspace.mkdir()
    proc = subprocess.run(
        [sys.executable, "-m", "rhizoma_cli", "capabilities", "--workspace", str(workspace)],
        capture_output=True, text=True, env=env, cwd=str(REPO),
    )
    assert proc.returncode == 0, proc.stderr
    envelope = json.loads(proc.stdout)
    assert envelope["kind"] == "rhizoma.capabilities"
    assert envelope["tools_published"] == CAPABILITY_TOOL_ORDER
    assert proc.stderr == ""


# --- search --expand: the opt-in candidate expansion (product-evolution E3b) ---


def _expansion_corpus_db(tmp_path):
    """A fixture Engram stand-in for the CLI seam: one lexically-invisible
    corpus row (id 10, never colliding with the wiki rows' ids) and one
    soft-deleted trap (id 11)."""
    db = tmp_path / "expansion.db"
    conn = sqlite3.connect(db)
    conn.execute(
        "CREATE TABLE observations (id INTEGER PRIMARY KEY, title TEXT, "
        "content TEXT, created_at TEXT, deleted_at TEXT)"
    )
    conn.executemany(
        "INSERT INTO observations VALUES (?, ?, ?, ?, ?)",
        [
            (10, "Zebra", "the zebra migration memoir", "2026-01-01", None),
            (11, "Deleted", "the zebra migration memoir deleted", "2026-01-02", "2026-01-03"),
        ],
    )
    conn.commit()
    conn.close()
    return db


class _ZebraStubProvider:
    """Deterministic semantic stub: dim0 fires on ``deployment`` or ``zebra``,
    dim1 on ``scaling``. The query "deployment" and the corpus row "the zebra
    migration memoir" are cosine 1.0 while sharing no lexical term."""

    def name(self):
        return "zebra-stub"

    def embed(self, texts, *, role="document"):
        return [
            [
                1.0 if ("deployment" in t or "zebra" in t) else 0.0,
                1.0 if "scaling" in t else 0.0,
            ]
            for t in texts
        ]

    def rerank(self, query, docs):
        return []

    def is_available(self):
        return True


def _install_expansion_facade(monkeypatch):
    """Swap the CLI's ``ContextRetrieval`` for a facade over a stub semantic
    retriever; the wiki rows stay the seeded ones, so only the expansion path
    can move the answer."""
    wiki = os.environ["JAI_CTX_WIKI_PATH"]
    retrieval = SmartRetrieval(
        provider=_ZebraStubProvider(),
        store=EmbeddingStore(cache_path=None),
        rerank_store=RerankStore(cache_path=None),
    )

    class _Facade:
        def __init__(self):
            self.retrieval = retrieval
            self.wiki_path = wiki

        def search(self, query, keyword_results=None, top_k=None, scope=None):
            return retrieval.smart_search(
                query, keyword_results=keyword_results, top_k=top_k, scope=scope
            )

    monkeypatch.setattr(rhizoma_cli, "ContextRetrieval", _Facade)


def test_search_help_documents_the_expand_flag(isolated_env):
    code, out, err = _run(["search", "--help"])
    assert code == 0
    assert "--expand" in out


def test_search_expand_merges_a_lexically_invisible_corpus_row(isolated_env, tmp_path, monkeypatch):
    """The flag enables the expansion for this invocation only: a corpus
    memory the wiki pool never surfaces merges into the results, and the
    soft-deleted trap stays out."""
    _install_expansion_facade(monkeypatch)
    db = _expansion_corpus_db(tmp_path)
    monkeypatch.setenv("NAN_ENGRAM_DB", str(db))
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    # Baseline: without the flag and with the capability off, the corpus is
    # never read and the answer is the plain ranking.
    plain_code, plain_out, _ = _run(["search", "--query", "deployment"])
    assert plain_code == 0
    assert 10 not in [r["id"] for r in json.loads(plain_out)]
    # With the flag: the invisible corpus memory merges.
    code, out, err = _run(["search", "--query", "deployment", "--expand"])
    assert code == 0
    ids = [r["id"] for r in json.loads(out)]
    assert 10 in ids
    assert 11 not in ids


def test_search_expand_capability_governs_the_default(isolated_env, tmp_path, monkeypatch):
    """The capability switch governs the default: with it on, a plain search
    expands without the flag; the flag still enables it for one invocation
    when the capability is off."""
    _install_expansion_facade(monkeypatch)
    db = _expansion_corpus_db(tmp_path)
    monkeypatch.setenv("NAN_ENGRAM_DB", str(db))
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("RHIZOMA_CANDIDATE_EXPANSION", "true")
    code, out, err = _run(["search", "--query", "deployment"])
    assert code == 0
    assert 10 in [r["id"] for r in json.loads(out)]


def test_search_expand_without_a_semantic_provider_is_byte_identical(isolated_env, tmp_path, monkeypatch):
    """With the real facade and no API key the keyword provider ranks: the
    corpus is read but ignored, and the output is byte-identical with or
    without the flag."""
    db = _expansion_corpus_db(tmp_path)
    monkeypatch.setenv("NAN_ENGRAM_DB", str(db))
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    plain = _run(["search", "--query", "deployment"])
    expanded = _run(["search", "--query", "deployment", "--expand"])
    assert plain[0] == 0 and expanded[0] == 0
    assert plain[1] == expanded[1]
    assert plain[2] == "" and expanded[2] == ""


def test_search_expand_degrades_without_an_engram_store(isolated_env, tmp_path, monkeypatch):
    """An absent Engram store costs the expansion, never the query: the output
    is byte-identical to the plain run."""
    _install_expansion_facade(monkeypatch)
    monkeypatch.setenv("NAN_ENGRAM_DB", str(tmp_path / "absent.db"))
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    plain = _run(["search", "--query", "deployment"])
    expanded = _run(["search", "--query", "deployment", "--expand"])
    assert expanded[0] == 0
    assert expanded[1] == plain[1]


# --- studio: the opt-in admin mode wiring (audit-v020 T3/S3) -------------------------
#
# The CLI contract for the studio control center: ``--admin`` is opt-in per
# session -- the per-session random token prints to the local console only,
# never in the JSON startup document (which could be captured and re-served)
# and never in any endpoint's JSON; the allowlisted Gaia mutations are the
# only writes; ``--gaia-state-dir`` names the caretaker state (the documented
# default under HOME otherwise) and ``--db`` names the store the caretaker
# tends. Without ``--admin`` the startup behavior is byte-identical to the
# read-only studio: no token line, GET-only server.

ADMIN_TOKEN_HEADER = "X-Rhizoma-Admin-Token"


def _studio_http(port, method, path, body=None, headers=None):
    """One request to a running studio, as ``(status, raw_body_text)``."""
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
        return resp.status, resp.read().decode("utf-8")
    finally:
        conn.close()


def _serve_studio(isolated_env, extra):
    """``rhiz studio --port 0`` plus *extra*, as a live subprocess."""
    env = _subprocess_env(isolated_env)
    return subprocess.Popen(
        [sys.executable, "-m", "rhizoma_cli", "studio", "--port", "0", *extra],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=env,
        cwd=str(REPO),
    )


def _read_startup_document(proc):
    """Accumulate stdout lines until the startup JSON document parses."""
    chunks = []
    while True:
        line = proc.stdout.readline()
        assert line, f"studio exited before its startup document: {proc.stderr.read()}"
        chunks.append(line)
        try:
            return json.loads("".join(chunks)), "".join(chunks)
        except json.JSONDecodeError:
            continue


def _terminate(proc):
    proc.terminate()
    try:
        proc.wait(timeout=5)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=5)


def _seed_old_note(db_path):
    """One old, low-retention observation -- a purge candidate -- at *db_path*."""
    from local_store import LocalStore
    from memory_stack import Observation

    store = LocalStore(db_path)
    store.write(
        [
            Observation(
                id="ep-old",
                title="Old note",
                content="an obsolete note from long ago",
                source="wiki",
                valid_from="2020-01-01T00:00:00+00:00",
                salience=0.0,
            )
        ]
    )
    store.close()


def test_studio_help_documents_the_admin_flags(isolated_env):
    code, out, err = _run(["studio", "--help"])
    assert code == 0
    assert "--admin" in out
    assert "--gaia-state-dir" in out
    assert "--port" in out and "--host" in out and "--db" in out


def test_studio_without_admin_prints_no_token_and_stays_get_only(isolated_env, tmp_path):
    db = tmp_path / "store.sqlite3"
    _seed_old_note(db)
    proc = _serve_studio(isolated_env, ["--db", str(db)])
    try:
        document, doc_text = _read_startup_document(proc)
        assert document["command"] == "studio"
        # The default startup document is byte-identical to the read-only studio.
        assert set(document) == {"command", "host", "port", "url", "pid"}
        assert "token" not in doc_text.lower()
        port = document["port"]
        status, body = _studio_http(port, "GET", "/api/stats")
        assert status == 200
        assert json.loads(body)["path"] == str(db)  # --db resolution honored
        # The GET-only rule holds with the new flags absent: every write 405.
        for method, path in (
            ("POST", "/api/admin/gaia/apply"),
            ("POST", "/api/admin/gaia/restore"),
            ("POST", "/api/episodes"),
            ("PUT", "/api/episodes"),
        ):
            status, _body = _studio_http(port, method, path, body="{}")
            assert status == 405, (method, path)
        # The startup output carries no token, now or after the run ends.
        _terminate(proc)
        rest = proc.stdout.read()
        assert "session token" not in doc_text + rest
        assert "admin mode" not in (doc_text + rest).lower()
    finally:
        _terminate(proc)


def test_studio_admin_prints_the_token_and_accepts_only_the_allowlisted_mutations(
    isolated_env, tmp_path
):
    db = tmp_path / "store.sqlite3"
    state_dir = tmp_path / "gaia-state"
    _seed_old_note(db)
    proc = _serve_studio(
        isolated_env,
        ["--admin", "--db", str(db), "--gaia-state-dir", str(state_dir)],
    )
    try:
        document, doc_text = _read_startup_document(proc)
        port = document["port"]
        # The token prints to the local console -- one line, and never in the
        # JSON document that could be captured and re-served.
        token_line = proc.stdout.readline()
        assert "session token" in token_line
        token = token_line.split("session token: ", 1)[1].strip()
        assert token
        assert token not in doc_text
        # The caretaker is configured over the --db store and the stated state
        # dir: the status readout is honest before any run.
        status, body = _studio_http(port, "GET", "/api/gaia/status")
        assert status == 200
        report = json.loads(body)
        assert report["available"] is True
        assert report["exists"] is False
        assert token not in body
        # A wrong token and a non-allowlisted route are refused; the
        # allowlisted mutation runs through gaia's own guards.
        status, _body = _studio_http(
            port,
            "POST",
            "/api/admin/gaia/apply",
            body='{"op": "cure"}',
            headers={ADMIN_TOKEN_HEADER: "wrong"},
        )
        assert status == 403
        status, _body = _studio_http(
            port,
            "POST",
            "/api/episodes",
            body="{}",
            headers={ADMIN_TOKEN_HEADER: token},
        )
        assert status == 403
        status, body = _studio_http(
            port,
            "POST",
            "/api/admin/gaia/apply",
            body='{"op": "purge"}',
            headers={ADMIN_TOKEN_HEADER: token},
        )
        assert status == 200
        assert json.loads(body)["counts"]["quarantined"] == 1
        # The stated state dir is honored: the caretaker wrote its checkpoint
        # and its bounded trace there, and the decision is recorded.
        assert (state_dir / "state.json").is_file()
        assert (state_dir / "trace.jsonl").is_file()
        # The quarantine really holds the purged key, and the token never
        # surfaces in any JSON readout.
        status, body = _studio_http(port, "GET", "/api/gaia/quarantine")
        assert status == 200
        quarantine = json.loads(body)
        assert [record["key"] for record in quarantine["records"]] == ["ep-old"]
        assert token not in body
        status, body = _studio_http(port, "GET", "/api/system")
        assert status == 200
        system = json.loads(body)
        assert system["admin"]["enabled"] is True
        assert token not in body
    finally:
        _terminate(proc)


def test_studio_admin_defaults_the_gaia_state_dir_under_home(isolated_env, tmp_path):
    db = tmp_path / "store.sqlite3"
    _seed_old_note(db)
    proc = _serve_studio(isolated_env, ["--admin", "--db", str(db)])
    try:
        document, _doc_text = _read_startup_document(proc)
        port = document["port"]
        token_line = proc.stdout.readline()
        token = token_line.split("session token: ", 1)[1].strip()
        # No --gaia-state-dir: the documented caretaker default under the
        # isolated HOME -- never the real user's home.
        status, body = _studio_http(port, "GET", "/api/gaia/status")
        assert status == 200
        assert json.loads(body)["available"] is True
        status, _body = _studio_http(
            port,
            "POST",
            "/api/admin/gaia/apply",
            body='{"op": "purge"}',
            headers={ADMIN_TOKEN_HEADER: token},
        )
        assert status == 200
        default_dir = (
            isolated_env / "cli-home" / ".local" / "share" / "rhizoma" / "gaia"
        )
        assert (default_dir / "state.json").is_file()
    finally:
        _terminate(proc)


def test_studio_gaia_state_dir_flag_enables_read_only_views_without_admin(
    isolated_env, tmp_path
):
    db = tmp_path / "store.sqlite3"
    state_dir = tmp_path / "gaia-state"
    proc = _serve_studio(
        isolated_env, ["--db", str(db), "--gaia-state-dir", str(state_dir)]
    )
    try:
        document, _doc_text = _read_startup_document(proc)
        port = document["port"]
        status, body = _studio_http(port, "GET", "/api/gaia/status")
        assert status == 200
        assert json.loads(body)["available"] is True
        # Visibility without admin: every mutation stays refused.
        status, _body = _studio_http(
            port, "POST", "/api/admin/gaia/apply", body='{"op": "cure"}'
        )
        assert status == 405
    finally:
        _terminate(proc)


def test_studio_refuses_a_blank_gaia_state_dir_with_exit_2(isolated_env):
    code, out, err = _run(["studio", "--admin", "--gaia-state-dir", "  "])
    assert code == 2
    assert out == ""
    assert "gaia-state-dir" in err


# --- search --batch: JSONL stdin/stdout batch mode (p0-cli-integration T2/S5) -----
#
# The batch contract: one process for many queries. JSONL requests on stdin,
# JSONL results on stdout in input order, each line carrying the query plus
# the exact result list the single-query ``search`` emits (the two are
# interchangeable); per-line failures are error objects for that line and the
# batch continues; the facade and the candidate source resolve once, never
# per line; the batch exits 0 when it ran and 2 on a usage error.


def _run_batch(argv, stdin_text):
    """``main(argv)`` with *stdin_text* on stdin, as ``(code, out, err)``."""
    import io
    import contextlib

    out, err = io.StringIO(), io.StringIO()
    real_stdin = sys.stdin
    sys.stdin = io.StringIO(stdin_text)
    try:
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = rhizoma_cli.main(list(argv))
    finally:
        sys.stdin = real_stdin
    return code, out.getvalue(), err.getvalue()


def _batch_lines(out):
    return [json.loads(line) for line in out.splitlines() if line.strip()]


def test_search_batch_round_trip_matches_single_query(isolated_env):
    """Every line carries the query plus the results; the results are the
    single-query response for the same query, so the two are interchangeable."""
    queries = ["deployment", "scaling", "zzzqqqq"]
    stdin_text = "\n".join(json.dumps({"query": q}) for q in queries) + "\n"
    code, out, err = _run_batch(["search", "--batch"], stdin_text)
    assert code == 0
    assert err == ""
    lines = _batch_lines(out)
    assert len(lines) == 3
    for line, query in zip(lines, queries):
        assert line["query"] == query
        single_code, single_out, _ = _run(["search", "--query", query])
        assert single_code == 0
        assert line["results"] == json.loads(single_out)
    # The deployment note leads its query; the zero-overlap query abstains.
    assert lines[0]["results"][0]["id"] == 1
    assert lines[2]["results"] == []


def test_search_batch_honors_top_k_and_scope(isolated_env):
    """Per-request ``top_k`` and ``scope`` behave as the single-query flags do."""
    stdin_text = "\n".join(
        [
            json.dumps({"query": "deployment", "top_k": 1}),
            json.dumps({"query": "deployment", "scope": {}}),
        ]
    )
    code, out, err = _run_batch(["search", "--batch"], stdin_text)
    assert code == 0
    lines = _batch_lines(out)
    assert len(lines[0]["results"]) == 1
    assert lines[0]["results"][0]["id"] == 1
    # An empty scope matches the plain items: the unscoped ranking.
    plain_code, plain_out, _ = _run(["search", "--query", "deployment"])
    assert lines[1]["results"] == json.loads(plain_out)


def test_search_batch_cli_flags_default_the_lines_that_omit_them(isolated_env):
    """``--top-k``/``--scope`` are batch-wide defaults; a line that names its
    own wins over the default."""
    stdin_text = "\n".join(
        [
            json.dumps({"query": "deployment"}),
            json.dumps({"query": "deployment", "top_k": 1}),
        ]
    )
    code, out, err = _run_batch(["search", "--batch", "--top-k", "2"], stdin_text)
    assert code == 0
    lines = _batch_lines(out)
    assert len(lines[0]["results"]) <= 2
    assert len(lines[1]["results"]) == 1


def test_search_batch_malformed_line_is_isolated(isolated_env):
    """A malformed line is an error object for that line; the batch continues
    and still exits 0."""
    stdin_text = "\n".join(
        [
            json.dumps({"query": "deployment"}),
            "not json at all",
            json.dumps({"query": "scaling"}),
        ]
    )
    code, out, err = _run_batch(["search", "--batch"], stdin_text)
    assert code == 0
    lines = _batch_lines(out)
    assert len(lines) == 3
    assert lines[0]["query"] == "deployment"
    assert lines[1]["line"] == 2
    assert "error" in lines[1]
    assert lines[2]["query"] == "scaling"


def test_search_batch_blank_lines_are_skipped_and_line_numbers_are_input_ones(
    isolated_env,
):
    stdin_text = '{"query": "deployment"}\n\nnot-json\n'
    code, out, err = _run_batch(["search", "--batch"], stdin_text)
    assert code == 0
    lines = _batch_lines(out)
    assert len(lines) == 2
    assert lines[0]["query"] == "deployment"
    # The error names the input line (3), not the output position.
    assert lines[1]["line"] == 3


def test_search_batch_bad_requests_are_per_line_errors(isolated_env):
    """Requests the contract refuses are error objects, one per line, and the
    batch keeps going: a non-object line, a missing/empty query, a non-positive
    top_k and a non-object scope each fail only their own line."""
    stdin_text = "\n".join(
        [
            json.dumps(["deployment"]),
            json.dumps({"top_k": 2}),
            json.dumps({"query": "   "}),
            json.dumps({"query": "deployment", "top_k": 0}),
            json.dumps({"query": "deployment", "scope": "not-a-dict"}),
            json.dumps({"query": "deployment"}),
        ]
    )
    code, out, err = _run_batch(["search", "--batch"], stdin_text)
    assert code == 0
    lines = _batch_lines(out)
    assert len(lines) == 6
    for line, lineno in zip(lines[:5], range(1, 6)):
        assert line["line"] == lineno
        assert line["error"]
        assert "results" not in line
    assert lines[5]["query"] == "deployment"
    assert lines[5]["results"]


def test_search_batch_refuses_query_combination(isolated_env):
    code, out, err = _run(["search", "--batch", "--query", "deployment"])
    assert code == 2
    assert out == ""
    assert "rhiz" in err


def test_search_without_query_is_a_usage_error(isolated_env):
    """``--query`` stays required outside batch mode: the refusal is a usage
    error (exit 2), as argparse's own refusal was."""
    code, out, err = _run(["search"])
    assert code == 2
    assert out == ""
    assert "query" in err.lower()


def test_search_batch_empty_stdin_is_an_empty_batch(isolated_env):
    code, out, err = _run_batch(["search", "--batch"], "")
    assert code == 0
    assert out == ""
    assert err == ""


def test_search_batch_resolves_the_facade_and_store_once(isolated_env, monkeypatch):
    """One process, many queries: the facade and the standalone-store
    resolution happen once for the whole batch, never per line."""
    facade_calls = {"n": 0}
    store_calls = {"n": 0}
    real_facade = rhizoma_cli.ContextRetrieval
    real_store_path = rhizoma_cli._resolve_local_store_path

    class _CountingFacade(real_facade):
        def __init__(self, *args, **kwargs):
            facade_calls["n"] += 1
            super().__init__(*args, **kwargs)

    def _counting_store_path():
        store_calls["n"] += 1
        return real_store_path()

    monkeypatch.setattr(rhizoma_cli, "ContextRetrieval", _CountingFacade)
    monkeypatch.setattr(
        rhizoma_cli, "_resolve_local_store_path", _counting_store_path
    )
    stdin_text = "\n".join(
        json.dumps({"query": q}) for q in ("deployment", "scaling", "zzzqqqq")
    )
    code, out, err = _run_batch(["search", "--batch"], stdin_text)
    assert code == 0
    assert len(_batch_lines(out)) == 3
    assert facade_calls["n"] == 1
    assert store_calls["n"] == 1


def test_search_batch_error_lines_never_print_a_credential(isolated_env, monkeypatch):
    """A failing query is an error object for its line, and the message is
    credential-redacted: the environment's key never reaches stdout."""
    sentinel = "sentinel-key-never-echoed-1234"
    monkeypatch.setenv("NAN_API_KEY", sentinel)

    def _boom(*args, **kwargs):
        raise RuntimeError(f"provider failed for {sentinel}")

    monkeypatch.setattr(rhizoma_cli, "_execute_search", _boom)
    stdin_text = json.dumps({"query": "deployment"}) + "\n" + json.dumps(
        {"query": "scaling"}
    )
    code, out, err = _run_batch(["search", "--batch"], stdin_text)
    assert code == 0
    lines = _batch_lines(out)
    assert len(lines) == 2
    assert lines[0]["line"] == 1
    assert "error" in lines[0]
    assert sentinel not in out
    assert sentinel not in err


def test_search_batch_failing_query_does_not_abort_the_batch(isolated_env, monkeypatch):
    """A query that raises fails its own line; the next line still runs and
    the batch exits 0."""
    real_execute = rhizoma_cli._execute_search
    state = {"fail": True}

    def _flaky(facade, rows, query, top_k, scope, expansion):
        if state["fail"]:
            state["fail"] = False
            raise ValueError("transient provider failure")
        return real_execute(facade, rows, query, top_k, scope, expansion)

    monkeypatch.setattr(rhizoma_cli, "_execute_search", _flaky)
    stdin_text = "\n".join(
        json.dumps({"query": q}) for q in ("deployment", "scaling")
    )
    code, out, err = _run_batch(["search", "--batch"], stdin_text)
    assert code == 0
    lines = _batch_lines(out)
    assert lines[0]["line"] == 1
    assert "transient provider failure" in lines[0]["error"]
    assert lines[1]["query"] == "scaling"
    assert lines[1]["results"]


def test_search_batch_help_documents_the_flag(isolated_env):
    code, out, err = _run(["search", "--help"])
    assert code == 0
    assert "--batch" in out
