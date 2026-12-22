"""Standalone mode (audit-2026-12 S4 / T3): Rhizoma runs without Engram.

The audit finding: "convertir el modo standalone en una modalidad oficialmente
soportada, con documentación, pruebas y configuración propias." These are the
integration tests for that modality: the CLI/MCP usable standalone (a seeded
``LocalStore`` + keyword or local-semantic retrieval as configured) with no
``~/.engram/engram.db``, zero required dependency, and a loud error naming the
remedy when neither Engram nor a standalone store is available.

Five boundaries, one per acceptance criterion:

(a) seeded LocalStore + standalone config + no engram.db + localOnly ->
    ``smart_search`` / ``find_related`` / ``build_context`` return results with
    no external network;
(b) unconfigured standalone and missing Engram -> an explicit error naming the
    remedy, never a silent empty;
(c) ``rhiz init --local-only`` writes the coherent standalone-capable config
    keys;
(d) the settings bridge round-trips the new standalone keys;
(e) audit-v020 S4 (standalone uniformity): the CLI resolves the same
    standalone config as Pi and MCP -- ``search``/``context`` rank the
    LocalStore when ``localStorePath`` is configured (environment or settings
    chain), ``backup``/``restore`` round-trip the store, and ``doctor`` reports
    the store's state -- with the same loud-remedy behaviour the MCP standalone
    route has, and no test touches the real user config or the external network.

No test here touches the external network: the keyword path needs no provider,
and the semantic arm (``find_related``) talks only to a loopback fake endpoint
that is closed on exit -- local-only mode accepts loopback, never a remote host.
"""

import json
import os
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
for _p in (REPO / "src", REPO / "tools" / "mcp", REPO / "tools" / "settings"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import local_store  # noqa: E402

BRIDGE = REPO / "tools" / "settings" / "settings_bridge.py"
EXAMPLE = REPO / "pi" / "rhizoma" / "settings.example.json"


# --- environment control ------------------------------------------------------

# Every variable the standalone path and the provider resolution read. The host
# environment must never decide what these tests resolve.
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


@pytest.fixture
def clean_env(monkeypatch):
    """A clean environment over a deterministic offline keyword provider."""
    for name in SCRUB:
        monkeypatch.delenv(name, raising=False)
    # The keyword path is the standalone default: no credential, no network.
    monkeypatch.setenv("NAN_PROVIDER", "keyword")
    monkeypatch.setenv("NAN_CACHE_PATH", "off")
    monkeypatch.setenv("NAN_RERANK_CACHE_PATH", "off")
    monkeypatch.setenv("NAN_MEMORY_GRAPH_PATH", "off")
    return monkeypatch


def _seed_store(path):
    """A seeded standalone LocalStore: two deployment records and one unrelated."""
    store = local_store.LocalStore(path)
    store.write(
        [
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
    )
    return store


class _FakeEmbedServer:
    """A loopback OpenAI-compatible endpoint answering ``/v1/embeddings`` only.

    ``find_related`` is semantic-only, so the standalone semantic test gives it
    a real loopback endpoint (local-only mode accepts loopback, never a remote
    host) instead of a mock: the real ``NaNProvider`` embeds through it and the
    real ranking runs. Embeddings are derived from the text length, so the
    cosine ranking is deterministic. Loopback only and closed on exit: no test
    here touches the external network.
    """

    def __init__(self):
        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                raw = self.rfile.read(int(self.headers.get("Content-Length") or 0))
                body = json.loads(raw or b"{}")
                payload = {
                    "data": [
                        {"index": i, "embedding": [float(len(text)), 1.0]}
                        for i, text in enumerate(body.get("input", []))
                    ]
                }
                data = json.dumps(payload).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, *args):  # never write test noise to stderr
                pass

        self._httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.base_url = f"http://127.0.0.1:{self._httpd.server_address[1]}/v1"
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)

    def __enter__(self):
        self._thread.start()
        return self

    def __exit__(self, *exc):
        self._httpd.shutdown()
        self._httpd.server_close()
        self._thread.join(timeout=10)
        return False


# --- (a) standalone retrieval against a seeded LocalStore ---------------------


def test_smart_search_reads_a_seeded_local_store_without_engram(clean_env, tmp_path):
    store_path = tmp_path / "store.sqlite3"
    _seed_store(store_path)
    clean_env.setenv("RHIZOMA_LOCAL_STORE_PATH", str(store_path))
    clean_env.setenv("RHIZOMA_LOCAL_ONLY", "1")
    # No Engram: the configured DB path does not exist.
    clean_env.setenv("NAN_ENGRAM_DB", str(tmp_path / "missing-engram.db"))

    import rhizoma_mcp as mcp

    results, error = mcp.run_smart_search("deployment pipeline config", top_k=5)
    assert error is None, error
    assert results, "standalone smart_search must return the LocalStore pool"
    ids = {r["id"] for r in results}
    assert {"deploy-1", "deploy-2"} <= ids
    assert "worktree-1" not in ids, "a record with no shared term is not a candidate"
    # The pool came from the local store, not Engram.
    assert all(r["provider"] == "keyword" for r in results)


def test_build_context_packs_local_store_results_without_engram(clean_env, tmp_path):
    store_path = tmp_path / "store.sqlite3"
    _seed_store(store_path)
    clean_env.setenv("RHIZOMA_LOCAL_STORE_PATH", str(store_path))
    clean_env.setenv("RHIZOMA_LOCAL_ONLY", "1")
    clean_env.setenv("NAN_ENGRAM_DB", str(tmp_path / "missing-engram.db"))

    import rhizoma_mcp as mcp

    bundle, error = mcp.run_build_context(
        "deployment pipeline config", max_tokens=400, top_k=5
    )
    assert error is None, error
    assert bundle is not None
    assert bundle["items"], "standalone build_context must pack LocalStore results"
    assert bundle["max_tokens"] == 400


def test_find_related_resolves_and_ranks_from_local_store(clean_env, tmp_path):
    store_path = tmp_path / "store.sqlite3"
    store = local_store.LocalStore(store_path)
    store.write(
        [
            {"id": "7", "title": "Query", "content": "deployment pipeline config notes"},
            {"id": "8", "title": "Related A", "content": "deployment pipeline uses config"},
            {"id": "9", "title": "Related B", "content": "deployment config pipeline"},
        ]
    )
    clean_env.setenv("RHIZOMA_LOCAL_STORE_PATH", str(store_path))
    clean_env.setenv("RHIZOMA_LOCAL_ONLY", "1")
    clean_env.setenv("NAN_ENGRAM_DB", str(tmp_path / "missing-engram.db"))

    # find_related is semantic-only: give the standalone run a loopback embed
    # endpoint (local-only accepts loopback) so the real provider ranks.
    with _FakeEmbedServer() as server:
        clean_env.setenv("RHIZOMA_EMBED_BASE_URL", server.base_url)
        clean_env.setenv("RHIZOMA_EMBED_API_KEY", "sk-local")
        clean_env.delenv("NAN_PROVIDER")  # auto -> the loopback semantic provider

        import rhizoma_mcp as mcp

        results, error = mcp.run_find_related(7, top_k=5)

    assert error is None, error
    assert results, "standalone find_related must return related memories"
    ids = {str(r["id"]) for r in results}
    assert {"8", "9"} <= ids, "the neighbours resolved from the LocalStore are returned"


# --- (b) neither Engram nor a standalone store: a loud remedy -----------------


def test_missing_engram_and_unconfigured_standalone_is_a_loud_remedy(
    clean_env, tmp_path
):
    # Standalone is NOT configured (RHIZOMA_LOCAL_STORE_PATH unset) and Engram
    # is missing: the tool must fail loudly naming the remedy, never return a
    # silent empty.
    clean_env.setenv("NAN_ENGRAM_DB", str(tmp_path / "missing-engram.db"))

    import rhizoma_mcp as mcp

    results, error = mcp.run_smart_search("deployment", top_k=5)
    assert results == []
    assert error is not None, "an unavailable candidate source is an error, not []"
    # The remedy names the standalone path: configure a LocalStore.
    assert "localStorePath" in error or "RHIZOMA_LOCAL_STORE_PATH" in error


def test_configured_but_unavailable_local_store_is_a_loud_remedy(clean_env, tmp_path):
    # Standalone IS configured but the store file is missing: the error names
    # the configured path and the remedy, never a silent empty.
    missing = tmp_path / "absent-store.sqlite3"
    clean_env.setenv("RHIZOMA_LOCAL_STORE_PATH", str(missing))
    clean_env.setenv("RHIZOMA_LOCAL_ONLY", "1")
    clean_env.setenv("NAN_ENGRAM_DB", str(tmp_path / "missing-engram.db"))

    import rhizoma_mcp as mcp

    results, error = mcp.run_smart_search("deployment", top_k=5)
    assert results == []
    assert error is not None
    assert str(missing) in error or "local store" in error.lower()


# --- (c) rhiz init --local-only writes a coherent standalone-capable config ---


def _cli_env(monkeypatch):
    """A scrubbed environment for the in-process CLI run."""
    for name in SCRUB:
        monkeypatch.delenv(name, raising=False)
    return monkeypatch


def test_init_local_only_writes_the_standalone_capable_config(tmp_path, monkeypatch):
    import io
    import contextlib
    import rhizoma_cli

    _cli_env(monkeypatch)
    target = tmp_path / "rhizoma.json"
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = rhizoma_cli.main(["init", "--path", str(target), "--local-only"])
    assert code == 0, err.getvalue()
    assert err.getvalue() == ""

    document = json.loads(target.read_text(encoding="utf-8"))
    # The Local-First guarantee and the loopback endpoints stay coherent.
    assert document["localOnly"] is True
    assert document["embedBaseUrl"].startswith("http://127.0.0.1")
    assert document["rerankBaseUrl"].startswith("http://127.0.0.1")
    # The standalone store location is part of the written config, so a
    # standalone deployment has a known place to point at.
    assert "localStorePath" in document, document
    assert document["localStorePath"]

    # The written file is a valid settings file: the bridge validates it.
    bridge = subprocess.run(
        [sys.executable, str(BRIDGE), str(target)],
        capture_output=True,
        text=True,
        cwd=str(REPO),
    )
    assert bridge.returncode == 0, bridge.stderr
    assert "Validation Error" not in bridge.stderr


# --- (d) the settings bridge round-trips the standalone keys ------------------


def _run_bridge(settings: dict, tmp_path):
    path = tmp_path / "settings.json"
    path.write_text(json.dumps(settings), encoding="utf-8")
    return subprocess.run(
        [sys.executable, str(BRIDGE), str(path)],
        capture_output=True,
        text=True,
        cwd=str(REPO),
    )


def test_local_store_path_converts_to_its_variable(tmp_path):
    result = _run_bridge({"localStorePath": "~/.local/share/rhizoma/store.sqlite3"}, tmp_path)
    assert result.returncode == 0, result.stderr
    assert (
        "RHIZOMA_LOCAL_STORE_PATH=~/.local/share/rhizoma/store.sqlite3"
        in result.stdout.splitlines()
    )


def test_local_store_path_null_emits_nothing(tmp_path):
    result = _run_bridge({"localStorePath": None}, tmp_path)
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == ""


def test_local_store_path_is_a_nullable_string_and_not_a_credential(tmp_path):
    sys.path.insert(0, str(REPO / "tools" / "settings"))
    import settings_bridge

    assert settings_bridge.MAPPING["localStorePath"] == "RHIZOMA_LOCAL_STORE_PATH"
    assert settings_bridge.SCHEMA["localStorePath"] == {
        "type": "string",
        "nullable": True,
    }
    assert not settings_bridge.is_forbidden_key("localStorePath")


def test_local_store_path_refuses_a_non_string(tmp_path):
    result = _run_bridge({"localStorePath": 42}, tmp_path)
    assert result.returncode == 1
    assert "Validation Error" in result.stderr
    assert "localStorePath" in result.stderr
    assert result.stdout == ""


def test_the_shipped_example_carries_the_standalone_key_as_null(tmp_path):
    # The preset the installer ships exposes the standalone key (as null, so it
    # emits nothing and the preset's emitted lines are unchanged) and the bridge
    # validates the example.
    document = json.loads(EXAMPLE.read_text(encoding="utf-8"))
    assert "localStorePath" in document
    assert document["localStorePath"] is None
    result = subprocess.run(
        [sys.executable, str(BRIDGE), str(EXAMPLE)],
        capture_output=True,
        text=True,
        cwd=str(REPO),
    )
    assert result.returncode == 0, result.stderr
    assert "RHIZOMA_LOCAL_STORE_PATH" not in result.stdout


# --- (e) standalone uniformity: the CLI resolves the same config (audit-v020 S4) ---


@pytest.fixture
def cli_env(monkeypatch, tmp_path):
    """A scrubbed environment for an in-process ``rhiz`` CLI run.

    The keyword provider is the standalone default (no credential, no network),
    the caches and the memory graph are off, and HOME points at a temporary
    directory so the global settings chain finds nothing: the real user config
    never decides what these tests resolve.
    """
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
    import io
    import contextlib
    import rhizoma_cli

    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = rhizoma_cli.main(list(argv))
    return code, out.getvalue(), err.getvalue()


def _write_settings(path, document):
    path.write_text(json.dumps(document), encoding="utf-8")
    return str(path)


def test_cli_search_reads_a_seeded_local_store_without_engram(cli_env, tmp_path):
    # audit-v020 S4: with localOnly + localStorePath set and no Engram,
    # ``rhiz search`` ranks the LocalStore -- the same pool the MCP standalone
    # route reads -- with the same keyword fallback and no network.
    store_path = tmp_path / "store.sqlite3"
    _seed_store(store_path)
    cli_env.setenv("RHIZOMA_LOCAL_STORE_PATH", str(store_path))
    cli_env.setenv("RHIZOMA_LOCAL_ONLY", "1")
    cli_env.setenv("NAN_ENGRAM_DB", str(tmp_path / "missing-engram.db"))

    code, out, err = _run_cli(["search", "--query", "deployment pipeline config"])
    assert code == 0, err
    assert err == ""
    results = json.loads(out)
    assert results, "standalone rhiz search must return the LocalStore pool"
    ids = {r["id"] for r in results}
    assert {"deploy-1", "deploy-2"} <= ids
    assert "worktree-1" not in ids, "a record with no shared term is not a candidate"
    # The keyword fallback ranks with no API key: the honest degradation.
    assert all(r["provider"] == "keyword" for r in results)


def test_cli_context_packs_local_store_results_without_engram(cli_env, tmp_path):
    store_path = tmp_path / "store.sqlite3"
    _seed_store(store_path)
    cli_env.setenv("RHIZOMA_LOCAL_STORE_PATH", str(store_path))
    cli_env.setenv("RHIZOMA_LOCAL_ONLY", "1")
    cli_env.setenv("NAN_ENGRAM_DB", str(tmp_path / "missing-engram.db"))

    code, out, err = _run_cli(
        ["context", "--query", "deployment pipeline config", "--max-tokens", "400"]
    )
    assert code == 0, err
    bundle = json.loads(out)
    assert set(bundle) == {"text", "items", "dropped", "tokens_used", "max_tokens"}
    assert bundle["max_tokens"] == 400
    assert bundle["items"], "standalone rhiz context must pack LocalStore results"


def test_cli_search_resolves_local_store_path_from_the_settings_chain(
    cli_env, tmp_path
):
    # The settings file is the Pi surface: ``localStorePath`` written there
    # (no environment variable) must reach the CLI exactly as it reaches the
    # bridge and the MCP server -- one config, three surfaces.
    store_path = tmp_path / "store.sqlite3"
    _seed_store(store_path)
    settings_file = _write_settings(
        tmp_path / "rhizoma.json",
        {"localOnly": True, "localStorePath": str(store_path)},
    )
    cli_env.setenv("RHIZOMA_SETTINGS", settings_file)
    cli_env.setenv("NAN_ENGRAM_DB", str(tmp_path / "missing-engram.db"))

    code, out, err = _run_cli(["search", "--query", "deployment pipeline config"])
    assert code == 0, err
    ids = {r["id"] for r in json.loads(out)}
    assert {"deploy-1", "deploy-2"} <= ids


def test_cli_env_local_store_path_beats_the_settings_chain(cli_env, tmp_path):
    # Precedence, the shipped one: the environment beats the settings chain.
    # The settings file points at a missing store; the environment at a seeded
    # one. Settings-first would make this a loud remedy; the run must rank the
    # environment store.
    store_path = tmp_path / "store.sqlite3"
    _seed_store(store_path)
    settings_file = _write_settings(
        tmp_path / "rhizoma.json",
        {"localStorePath": str(tmp_path / "absent-store.sqlite3")},
    )
    cli_env.setenv("RHIZOMA_SETTINGS", settings_file)
    cli_env.setenv("RHIZOMA_LOCAL_STORE_PATH", str(store_path))

    code, out, err = _run_cli(["search", "--query", "deployment pipeline config"])
    assert code == 0, err
    ids = {r["id"] for r in json.loads(out)}
    assert {"deploy-1", "deploy-2"} <= ids


def test_cli_search_configured_but_unavailable_store_is_a_loud_remedy(
    cli_env, tmp_path
):
    # The same loud-remedy contract the MCP standalone route has: a configured
    # but unreadable store is an error naming the remedy, never a silent empty.
    missing = tmp_path / "absent-store.sqlite3"
    cli_env.setenv("RHIZOMA_LOCAL_STORE_PATH", str(missing))
    cli_env.setenv("RHIZOMA_LOCAL_ONLY", "1")

    code, out, err = _run_cli(["search", "--query", "deployment"])
    assert code == 1
    assert out == ""
    assert "rhiz" in err
    assert str(missing) in err
    assert "localStorePath" in err or "RHIZOMA_LOCAL_STORE_PATH" in err


def test_cli_search_refuses_a_non_string_local_store_path_in_settings(
    cli_env, tmp_path
):
    # A hand-edited settings file with the wrong shape is a loud refusal
    # naming the key, never a crash or a silent fall back.
    settings_file = _write_settings(
        tmp_path / "rhizoma.json", {"localStorePath": 42}
    )
    cli_env.setenv("RHIZOMA_SETTINGS", settings_file)

    code, out, err = _run_cli(["search", "--query", "deployment"])
    assert code == 1
    assert out == ""
    assert "localStorePath" in err


def test_cli_backup_and_restore_round_trip_the_local_store(cli_env, tmp_path):
    # audit-v020 S4: the backup/restore paths work against the LocalStore --
    # through the store's own atomic, version-gated backup/restore, not the
    # sidecar bundle path.
    store_path = tmp_path / "store.sqlite3"
    _seed_store(store_path)
    before = {o.id for o in local_store.LocalStore(store_path).observations()}
    assert before == {"deploy-1", "deploy-2", "worktree-1"}

    backup_path = tmp_path / "store-backup.sqlite3"
    code, out, err = _run_cli(
        ["backup", "--out", str(backup_path), "--store", str(store_path)]
    )
    assert code == 0, err
    report = json.loads(out)
    assert report["mode"] == "local_store"
    assert report["store"] == str(store_path)
    assert report["out"] == str(backup_path)

    # Mutate the store after the backup, then restore into a fresh store.
    local_store.LocalStore(store_path).write(
        [{"id": "extra-1", "title": "Extra", "content": "a row added later"}]
    )
    target = tmp_path / "restored.sqlite3"
    code, out, err = _run_cli(
        ["restore", "--store", str(target), str(backup_path)]
    )
    assert code == 0, err
    report = json.loads(out)
    assert report["mode"] == "local_store"
    assert report["rows"] == 3
    restored = {o.id for o in local_store.LocalStore(target).observations()}
    assert restored == before


def test_cli_backup_and_restore_use_the_configured_store_without_flags(
    cli_env, tmp_path
):
    # Standalone uniformity: with localStorePath configured (settings chain),
    # ``rhiz backup``/``rhiz restore`` need no flag -- the config decides, the
    # way it decides for the MCP candidate route.
    store_path = tmp_path / "store.sqlite3"
    _seed_store(store_path)
    settings_file = _write_settings(
        tmp_path / "rhizoma.json", {"localStorePath": str(store_path)}
    )
    cli_env.setenv("RHIZOMA_SETTINGS", settings_file)

    backup_path = tmp_path / "store-backup.sqlite3"
    code, out, err = _run_cli(["backup", "--out", str(backup_path)])
    assert code == 0, err
    report = json.loads(out)
    assert report["mode"] == "local_store"
    assert report["store"] == str(store_path)

    target = tmp_path / "restored.sqlite3"
    code, out, err = _run_cli(["restore", str(backup_path), "--store", str(target)])
    assert code == 0, err
    assert json.loads(out)["rows"] == 3

    # Config-driven restore: no --store/--target, the configured store is the
    # target (it holds the same three rows; the restore replaces the contents).
    code, out, err = _run_cli(["restore", str(backup_path)])
    assert code == 0, err
    report = json.loads(out)
    assert report["mode"] == "local_store"
    assert report["path"] == str(store_path)
    assert report["rows"] == 3


def test_cli_restore_needs_a_target_or_a_store(cli_env, tmp_path):
    # Neither file-mode --target, --store, nor a configured store: a usage
    # refusal, never a crash.
    code, out, err = _run_cli(["restore", str(tmp_path / "any.zip")])
    assert code == 2
    assert out == ""
    assert "--store" in err or "--target" in err


def test_cli_backup_refuses_store_and_files_together(cli_env, tmp_path):
    source = tmp_path / "notes.txt"
    source.write_text("bytes\n", encoding="utf-8")
    store_path = tmp_path / "store.sqlite3"
    _seed_store(store_path)
    code, out, err = _run_cli(
        [
            "backup", "--out", str(tmp_path / "b.zip"),
            "--store", str(store_path), str(source),
        ]
    )
    assert code == 2
    assert out == ""


def test_cli_restore_refuses_overwrite_with_store(cli_env, tmp_path):
    # ``--overwrite`` belongs to file-mode restore; the store restore replaces
    # the contents atomically by design, so the combination is a usage refusal.
    store_path = tmp_path / "store.sqlite3"
    _seed_store(store_path)
    backup_path = tmp_path / "store-backup.sqlite3"
    local_store.LocalStore(store_path).backup(backup_path)
    code, out, err = _run_cli(
        ["restore", str(backup_path), "--store", str(store_path), "--overwrite"]
    )
    assert code == 2
    assert out == ""


def test_cli_doctor_reports_the_unconfigured_store_as_data(cli_env):
    code, out, err = _run_cli(["doctor", "--no-probe"])
    assert code == 0
    report = json.loads(out)
    assert list(report) == [
        "provider", "local_only", "settings_local_only", "settings_source",
        "embed", "rerank", "local_store", "ok", "issues",
    ]
    store = report["local_store"]
    assert store["configured"] is False
    assert store["available"] is None
    assert store["path"] is None
    assert report["ok"] is True


def test_cli_doctor_reports_a_configured_available_store(cli_env, tmp_path):
    store_path = tmp_path / "store.sqlite3"
    _seed_store(store_path)
    cli_env.setenv("RHIZOMA_LOCAL_STORE_PATH", str(store_path))
    cli_env.setenv("RHIZOMA_LOCAL_ONLY", "1")
    cli_env.setenv("RHIZOMA_EMBED_BASE_URL", "http://127.0.0.1:8082/v1")
    cli_env.setenv("RHIZOMA_RERANK_BASE_URL", "http://127.0.0.1:8082/v1")

    code, out, err = _run_cli(["doctor", "--no-probe"])
    assert code == 0, err
    report = json.loads(out)
    store = report["local_store"]
    assert store["configured"] is True
    assert store["path"] == str(store_path)
    assert store["source"] == "env"
    assert store["available"] is True
    assert store["observations"] == 3
    assert store["schema_version"] == local_store.SCHEMA_VERSION
    assert report["ok"] is True
    # The store check is read-only: the file is untouched.


def test_cli_doctor_reads_the_store_path_from_the_settings_chain(cli_env, tmp_path):
    store_path = tmp_path / "store.sqlite3"
    _seed_store(store_path)
    settings_file = _write_settings(
        tmp_path / "rhizoma.json", {"localStorePath": str(store_path)}
    )
    cli_env.setenv("RHIZOMA_SETTINGS", settings_file)

    code, out, err = _run_cli(["doctor", "--no-probe"])
    assert code == 0, err
    report = json.loads(out)
    store = report["local_store"]
    assert store["configured"] is True
    assert store["source"] == "settings"
    assert store["available"] is True


def test_cli_doctor_configured_but_unavailable_store_fails_loudly(cli_env, tmp_path):
    missing = tmp_path / "absent-store.sqlite3"
    cli_env.setenv("RHIZOMA_LOCAL_STORE_PATH", str(missing))

    code, out, err = _run_cli(["doctor", "--no-probe"])
    # The report is still emitted -- doctor's failure path carries the document
    # -- and the exit code names the readiness failure.
    assert code == 1
    report = json.loads(out)
    store = report["local_store"]
    assert store["configured"] is True
    assert store["available"] is False
    assert store["detail"]
    assert report["ok"] is False
    assert any("localStorePath" in issue or "RHIZOMA_LOCAL_STORE_PATH" in issue
               for issue in report["issues"])
    assert err != ""


def test_cli_doctor_fresh_install_shape_is_informational_not_enforced(
    cli_env, tmp_path
):
    # (a) The fresh-install shape: the settings chain carries the shipped
    # preset (localOnly:true + loopback endpoints), the environment is silent.
    # The CLI's provider resolution reads the environment only (documented
    # design), so its guard stays OFF, the settings request is reported
    # informatively, and a fresh install stays green (the install.sh
    # regression this closes: a settings-carried guard must never fail doctor
    # on the environment's endpoints).
    settings_file = _write_settings(
        tmp_path / "rhizoma.json",
        {
            "localOnly": True,
            "embedBaseUrl": "http://127.0.0.1:8082/v1",
            "rerankBaseUrl": "http://127.0.0.1:8082/v1",
        },
    )
    cli_env.setenv("RHIZOMA_SETTINGS", settings_file)

    code, out, err = _run_cli(["doctor", "--no-probe"])
    assert code == 0, err
    report = json.loads(out)
    assert report["local_only"] is False
    assert report["settings_local_only"] is True
    assert report["ok"] is True
    assert any("localOnly" in issue for issue in report["issues"])


def test_cli_doctor_explicit_env_local_only_false_beats_the_settings_chain(
    cli_env, tmp_path
):
    # (b) B1: the environment wins both when true and when false. An explicit
    # RHIZOMA_LOCAL_ONLY=false plus a settings localOnly:true must stay OFF --
    # the settings chain may only be consulted when the environment is silent --
    # and the remote URL the environment sets is reported, never rejected.
    settings_file = _write_settings(
        tmp_path / "rhizoma.json", {"localOnly": True}
    )
    cli_env.setenv("RHIZOMA_SETTINGS", settings_file)
    cli_env.setenv("RHIZOMA_LOCAL_ONLY", "false")
    cli_env.setenv("RHIZOMA_EMBED_BASE_URL", "https://api.nan.builders/v1")

    code, out, err = _run_cli(["doctor", "--no-probe"])
    assert code == 0, err
    report = json.loads(out)
    assert report["local_only"] is False
    assert report["settings_local_only"] is True
    assert report["ok"] is True
    assert report["embed"]["base_url"] == "https://api.nan.builders/v1"
    assert report["embed"]["loopback"] is False


def test_cli_doctor_settings_local_only_never_fails_a_silent_env(cli_env, tmp_path):
    # A settings-carried localOnly never enforces against the environment's
    # endpoints: with a silent env the unconfigured remote defaults are
    # reported, not rejected -- exit 0, guard off, the settings request noted
    # informationally.
    settings_file = _write_settings(
        tmp_path / "rhizoma.json", {"localOnly": True}
    )
    cli_env.setenv("RHIZOMA_SETTINGS", settings_file)

    code, out, err = _run_cli(["doctor", "--no-probe"])
    assert code == 0, err
    report = json.loads(out)
    assert report["local_only"] is False
    assert report["settings_local_only"] is True
    assert report["ok"] is True
    assert any("localOnly" in issue for issue in report["issues"])


def test_cli_doctor_blank_env_guard_is_silent_and_settings_stay_informational(
    cli_env, tmp_path
):
    # Blank is absent, the shipped convention: an empty RHIZOMA_LOCAL_ONLY is
    # no explicit value, so the env chain stays silent and the settings
    # request stays informational -- the guard stays off.
    settings_file = _write_settings(
        tmp_path / "rhizoma.json", {"localOnly": True}
    )
    cli_env.setenv("RHIZOMA_SETTINGS", settings_file)
    cli_env.setenv("RHIZOMA_LOCAL_ONLY", "")
    cli_env.setenv("RHIZOMA_EMBED_BASE_URL", "http://127.0.0.1:8082/v1")
    cli_env.setenv("RHIZOMA_RERANK_BASE_URL", "http://127.0.0.1:8082/v1")

    code, out, err = _run_cli(["doctor", "--no-probe"])
    assert code == 0, err
    report = json.loads(out)
    assert report["local_only"] is False
    assert report["settings_local_only"] is True


def test_cli_doctor_explicit_env_local_only_one_is_on(cli_env, tmp_path):
    # (c) The explicit environment value decides: env 1 plus a settings true
    # plus loopback endpoints -- the guard is on and green.
    settings_file = _write_settings(
        tmp_path / "rhizoma.json", {"localOnly": True}
    )
    cli_env.setenv("RHIZOMA_SETTINGS", settings_file)
    cli_env.setenv("RHIZOMA_LOCAL_ONLY", "1")
    cli_env.setenv("RHIZOMA_EMBED_BASE_URL", "http://127.0.0.1:8082/v1")
    cli_env.setenv("RHIZOMA_RERANK_BASE_URL", "http://127.0.0.1:8082/v1")

    code, out, err = _run_cli(["doctor", "--no-probe"])
    assert code == 0, err
    report = json.loads(out)
    assert report["local_only"] is True
    assert report["settings_local_only"] is True
    assert report["ok"] is True


def test_cli_doctor_env_guard_over_the_unconfigured_default_attribution(
    cli_env, tmp_path
):
    # (d) The explicit env guard enforces: env 1 plus a settings true plus the
    # unconfigured remote defaults (no URL set, no credential, so the resolver
    # stays silent and the report rule owns the rejection) -- exit 1 with the
    # "(the unconfigured default)" attribution, never a misattributed origin.
    from provider_config import local_only_rejection

    settings_file = _write_settings(
        tmp_path / "rhizoma.json", {"localOnly": True}
    )
    cli_env.setenv("RHIZOMA_SETTINGS", settings_file)
    cli_env.setenv("RHIZOMA_LOCAL_ONLY", "1")

    code, out, err = _run_cli(["doctor", "--no-probe"])
    assert code == 1
    expected_embed = local_only_rejection(
        "embed",
        "embed_base_url",
        "https://api.nan.builders/v1",
        "the unconfigured default",
        "RHIZOMA_EMBED_BASE_URL",
    )
    expected_rerank = local_only_rejection(
        "rerank",
        "rerank_base_url",
        "https://api.nan.builders/v1",
        "the unconfigured default",
        "RHIZOMA_RERANK_BASE_URL",
    )
    assert expected_embed in err
    assert expected_rerank in err
    report = json.loads(out)
    assert report["local_only"] is True
    assert report["ok"] is False


# --- durable regression pins (independent verification of b66b7b7) -----------


def test_local_store_candidate_store_is_read_only_and_never_registered(
    clean_env, tmp_path
):
    store_path = tmp_path / "store.sqlite3"
    seed = _seed_store(store_path)
    # Close the seeding connection before the baseline: closing bumps the
    # SQLite header change-counter, so an orphaned seed store finalized later
    # by the GC would move the very bytes this test compares against. The
    # baseline must be the true post-seed, post-close state.
    seed.close()
    before = store_path.read_bytes()

    import candidate_store
    import rhizoma_mcp as mcp

    store = mcp.get_local_store_candidate_store(store_path)
    assert store.is_available()

    # Reads leave the store file's bytes untouched: no temp file, no journal,
    # no rewrite -- the standalone store belongs to the caller.
    results = store.search("deployment pipeline", top_k=5)
    assert results, "the seeded rows score under the keyword policy"
    assert store.get("deploy-1") is not None
    assert store.get("missing-id") is None
    assert store_path.read_bytes() == before

    # Every write is refused loudly, and a refused write changes nothing.
    candidates = [{"id": "new-1", "title": "New", "content": "new content"}]
    for operation, call in (
        ("add", lambda: store.add(candidates)),
        ("upsert", lambda: store.upsert(candidates)),
        ("delete", lambda: store.delete(["deploy-1"])),
    ):
        with pytest.raises(candidate_store.ReadOnlyCandidateStoreError):
            call()
    assert store_path.read_bytes() == before

    # The shipped registry stays exactly {engram, memory, caller}: the local
    # store is a transport built here, never a registered candidate source.
    assert set(candidate_store.CANDIDATE_SOURCES) == {"engram", "memory", "caller"}
    assert "local_store" not in candidate_store.CANDIDATE_SOURCES


def test_observations_on_a_missing_file_is_empty_and_creates_nothing(tmp_path):
    # The standalone candidate path scores the whole store, so a missing file
    # must read as an empty list and leave the filesystem untouched: no file,
    # no directory, nothing created by a read.
    missing = tmp_path / "absent-store.sqlite3"
    store = local_store.LocalStore(missing)
    assert store.observations() == []
    assert not missing.exists()


def test_build_context_with_missing_engram_names_the_standalone_remedy(
    clean_env, tmp_path
):
    # Standalone unconfigured and Engram missing: build_context fails loudly
    # through the same retrieval path, and its error names the standalone
    # remedy -- never a silent empty bundle.
    clean_env.setenv("NAN_ENGRAM_DB", str(tmp_path / "missing-engram.db"))

    import rhizoma_mcp as mcp

    bundle, error = mcp.run_build_context("deployment", max_tokens=400, top_k=5)
    assert bundle is None
    assert error is not None, "a missing candidate source is an error, not a bundle"
    assert "localStorePath" in error or "RHIZOMA_LOCAL_STORE_PATH" in error


def test_plain_init_does_not_write_the_standalone_key(tmp_path, monkeypatch):
    # Plain ``rhiz init`` (no --local-only, no RHIZOMA_LOCAL_ONLY) writes the
    # base config only: ``localStorePath`` belongs to the standalone-capable
    # half of the flag and is not invented for a plain deployment.
    import io
    import contextlib
    import rhizoma_cli

    _cli_env(monkeypatch)
    target = tmp_path / "rhizoma.json"
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = rhizoma_cli.main(["init", "--path", str(target)])
    assert code == 0, err.getvalue()

    document = json.loads(target.read_text(encoding="utf-8"))
    assert "localStorePath" not in document, document

    # The written file is still a valid settings file for the bridge.
    bridge = subprocess.run(
        [sys.executable, str(BRIDGE), str(target)],
        capture_output=True,
        text=True,
        cwd=str(REPO),
    )
    assert bridge.returncode == 0, bridge.stderr
    assert "Validation Error" not in bridge.stderr
