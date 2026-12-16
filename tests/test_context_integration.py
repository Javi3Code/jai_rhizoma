"""T15 (audit S6): the token-budgeted context builder exposed through every transport.

One feature, four surfaces, one contract: ``ContextRetrieval.context()`` on the
facade, the ``build_context`` MCP tool, the settings bridge ``--call`` command
and the Pi extension registration all return the same bundle serialization --
``text``, ``items``, ``dropped``, ``tokens_used``, ``max_tokens`` -- built by
``src/context_builder.py`` over the same retrieval ``smart_search`` runs.

Hermetic by construction: the MCP subprocess and the bridge subprocess get a
scrubbed environment (no credential, provider pinned to ``keyword``, caches on
``-``, Engram candidates off), so no test here spends quota, writes outside the
worktree or reads the real Engram DB. The empty pool is the honest end-to-end
answer there; the facade tests use a recording retriever to pin argument
forwarding exactly.
"""

import json
import os
import re
import subprocess
import sys

import pytest

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _path in (
    os.path.join(REPO_ROOT, "src"),
    os.path.join(REPO_ROOT, "tools", "mcp"),
    os.path.join(REPO_ROOT, "tests"),
):
    if _path not in sys.path:
        sys.path.insert(0, _path)

import jai_context_retrieval_mcp as mcp  # noqa: E402
from jai_context_retrieval import (  # noqa: E402
    ContextRetrieval,
    MODE_ENV,
    MODE_READ,
    SIDECAR_PATH_ENV,
    WIKI_PATH_ENV,
)
from test_tool_loading import NODE, Server, base_settings, run_extension  # noqa: E402

BRIDGE = os.path.join(REPO_ROOT, "tools", "settings", "settings_bridge.py")
PI_INDEX = os.path.join(REPO_ROOT, "pi", "jai-context-retrieval", "index.ts")

BUNDLE_KEYS = {"text", "items", "dropped", "tokens_used", "max_tokens"}

SCRUBBED_PREFIXES = ("NAN_", "JAI_CTX_", "OPENAI_", "SMART_RETRIEVAL_")


def hermetic_env(extra=None):
    """The environment the MCP suite itself pins: no credential, no disk, no pool."""
    env = {
        key: value
        for key, value in os.environ.items()
        if not key.startswith(SCRUBBED_PREFIXES)
    }
    env.update(
        {
            "NAN_PROVIDER": "keyword",
            "NAN_CACHE_PATH": "-",
            "NAN_RERANK_CACHE_PATH": "-",
            "NAN_USE_ENGRAM_CANDIDATES": "false",
            "NAN_TELEMETRY_MODE": "test",
            "PYTHONIOENCODING": "utf-8",
        }
    )
    env.update(extra or {})
    return env


# --------------------------------------------------------------------------
# The facade: ContextRetrieval.context(query, *, max_tokens, top_k, scope).
# --------------------------------------------------------------------------


class RecordingRetriever:
    """A stand-in that records what ``context()`` forwarded to ``search()``."""

    def __init__(self, results):
        self.results = results
        self.calls = []

    def smart_search(self, query, keyword_results=None, top_k=None, scope=None):
        self.calls.append({"query": query, "top_k": top_k, "scope": scope})
        return self.results


def sample_results():
    return [
        {"id": 1, "content": "high", "score": 0.9, "trust": 0.5},
        {"id": 2, "content": "low", "score": 0.1, "trust": 0.5},
    ]


def facade(retriever, tmp_path=None):
    env = {MODE_ENV: MODE_READ}
    if tmp_path is not None:
        env[WIKI_PATH_ENV] = str(tmp_path / "wiki.json")
        env[SIDECAR_PATH_ENV] = str(tmp_path / "provenance.json")
    return ContextRetrieval(retrieval=retriever, env=env)


def test_facade_context_returns_the_bundle():
    rec = RecordingRetriever(sample_results())
    bundle = facade(rec).context("q", max_tokens=100)
    assert set(bundle) == BUNDLE_KEYS
    # Priority order: score desc, so the 0.9 item comes first.
    assert [r["id"] for r in bundle["items"]] == [1, 2]
    assert bundle["dropped"] == []
    assert bundle["max_tokens"] == 100
    assert bundle["tokens_used"] <= 100
    assert bundle["text"]


def test_facade_context_forwards_scope_and_top_k():
    rec = RecordingRetriever(sample_results())
    scope = {"agent": "coder"}
    facade(rec).context("q", max_tokens=100, top_k=3, scope=scope)
    assert rec.calls == [{"query": "q", "top_k": 3, "scope": scope}]


def test_facade_context_strict_budget_drops_what_does_not_fit():
    # One section is "ID: <id>\n<content>" (9 chars for id 1 -> 3 tokens with
    # the default counter), so a budget of 1 fits nothing and drops everything.
    rec = RecordingRetriever(sample_results())
    bundle = facade(rec).context("q", max_tokens=1)
    assert bundle["items"] == []
    assert bundle["dropped"] == sample_results()
    assert bundle["tokens_used"] == 0
    assert bundle["text"] == ""


def test_facade_context_zero_budget_drops_everything():
    rec = RecordingRetriever(sample_results())
    bundle = facade(rec).context("q", max_tokens=0)
    assert bundle["items"] == []
    assert bundle["text"] == ""
    assert bundle["tokens_used"] == 0
    assert bundle["max_tokens"] == 0


def test_facade_context_writes_nothing_in_read_mode(tmp_path):
    rec = RecordingRetriever(sample_results())
    facade(rec, tmp_path).context("q", max_tokens=100)
    assert list(tmp_path.rglob("*")) == []


# --------------------------------------------------------------------------
# The MCP tool end-to-end: real stdio server, hermetic environment.
# --------------------------------------------------------------------------


def test_mcp_build_context_is_published_and_returns_the_bundle():
    with Server() as server:
        by_name = {tool["name"]: tool for tool in server.tools()}
        assert "build_context" in by_name
        schema = by_name["build_context"]["inputSchema"]
        assert schema["type"] == "object"
        assert schema["required"] == ["query", "max_tokens"]
        assert set(schema["properties"]) == {"query", "max_tokens", "top_k", "scope"}
        assert schema["properties"]["scope"] == {"type": "object"}
        assert "scope" not in schema["required"]
        resp = server.call("build_context", {"query": "test query", "max_tokens": 100})

    assert "result" in resp
    result = resp["result"]
    assert set(result) == {"content"}
    bundle = json.loads(result["content"][0]["text"])
    assert set(bundle) == BUNDLE_KEYS
    # Hermetic env: no candidate pool and the keyword provider, so the honest
    # end-to-end answer is an empty bundle -- never an error, never a crash.
    assert bundle["items"] == []
    assert bundle["dropped"] == []
    assert bundle["tokens_used"] == 0
    assert bundle["max_tokens"] == 100


def test_mcp_build_context_invalid_inputs_are_refused():
    cases = [
        {"query": "q"},  # missing max_tokens
        {"query": "q", "max_tokens": 0},
        {"query": "q", "max_tokens": "abc"},
        {"query": "q", "max_tokens": True},
    ]
    with Server() as server:
        server.request("initialize")
        for arguments in cases:
            resp = server.call("build_context", arguments)
            assert "result" not in resp
            assert resp["error"]["code"] == -32603
            assert "max_tokens" in resp["error"]["message"]
            assert "positive integer" in resp["error"]["message"]
        scope_resp = server.call(
            "build_context",
            {"query": "q", "max_tokens": 10, "scope": {"kind": "banana"}},
        )
    assert "result" not in scope_resp
    assert scope_resp["error"]["code"] == -32603
    assert "unknown scope kind" in scope_resp["error"]["message"]
    assert "banana" in scope_resp["error"]["message"]


# --------------------------------------------------------------------------
# handle_call directly: the validation belongs to the tool, not the loop.
# --------------------------------------------------------------------------


def test_handle_call_build_context_returns_the_bundle(monkeypatch):
    monkeypatch.setattr(
        mcp, "run_smart_search", lambda query, top_k=10, scope=None: (sample_results(), None)
    )
    out = mcp.handle_call(
        "build_context", {"query": "q", "max_tokens": 100, "top_k": 3, "scope": {"agent": "coder"}}
    )
    bundle = json.loads(out["content"][0]["text"])
    assert set(bundle) == BUNDLE_KEYS
    assert [r["id"] for r in bundle["items"]] == [1, 2]


def test_handle_call_rejects_invalid_max_tokens():
    for bad in (None, 0, -3, "abc", True, 1.5):
        with pytest.raises(ValueError) as raised:
            mcp.handle_call("build_context", {"query": "q", "max_tokens": bad}, env={})
        assert "max_tokens" in str(raised.value)
        assert "positive integer" in str(raised.value)


def test_handle_call_requires_query():
    with pytest.raises(ValueError) as raised:
        mcp.handle_call("build_context", {"max_tokens": 10}, env={})
    assert "query" in str(raised.value)


# --------------------------------------------------------------------------
# The settings bridge: --call build_context forwards and reports errors.
# --------------------------------------------------------------------------


def run_bridge(args, tmp_path, settings=None):
    settings_path = str(tmp_path / "settings.json")
    with open(settings_path, "w", encoding="utf-8") as handle:
        json.dump(settings if settings is not None else {}, handle)
    return subprocess.run(
        [
            sys.executable,
            BRIDGE,
            settings_path,
            "--call",
            "build_context",
            "--args",
            json.dumps(args),
        ],
        capture_output=True,
        text=True,
        cwd=REPO_ROOT,
        env=hermetic_env(),
    )


def test_bridge_build_context_returns_the_bundle(tmp_path):
    result = run_bridge({"query": "test query", "max_tokens": 100}, tmp_path)
    assert result.returncode == 0, result.stderr
    bundle = json.loads(result.stdout)
    assert set(bundle) == BUNDLE_KEYS
    assert bundle["items"] == []
    assert bundle["tokens_used"] == 0
    assert bundle["max_tokens"] == 100


def test_bridge_build_context_forwards_scope_through_validation(tmp_path):
    """An unknown scope kind reaches ``_validate_scope``: the bridge forwards
    the scope instead of dropping it, and the error travels as a payload."""
    result = run_bridge(
        {"query": "q", "max_tokens": 10, "scope": {"kind": "banana"}}, tmp_path
    )
    assert result.returncode == 0, result.stderr
    payload = json.loads(result.stdout)
    assert "error" in payload
    assert "unknown scope kind" in payload["error"]
    assert "banana" in payload["error"]


def test_bridge_build_context_rejects_non_positive_max_tokens(tmp_path):
    result = run_bridge({"query": "q", "max_tokens": 0}, tmp_path)
    assert result.returncode == 0, result.stderr
    payload = json.loads(result.stdout)
    assert "error" in payload
    assert "max_tokens" in payload["error"]
    assert "positive integer" in payload["error"]


# --------------------------------------------------------------------------
# The Pi extension: registration and schema parity.
# --------------------------------------------------------------------------


@pytest.mark.skipif(NODE is None, reason="node is not on PATH")
def test_extension_registers_build_context_with_the_shared_description(tmp_path):
    observed = run_extension(str(tmp_path), base_settings())
    by_name = {tool["name"]: tool for tool in observed["tools"]}
    assert set(by_name) == {"smart_search", "find_related", "build_context"}
    assert by_name["build_context"]["description"] == mcp.BUILD_CONTEXT_DESCRIPTION
    assert by_name["build_context"]["hasParameters"]
    assert by_name["build_context"]["promptSnippet"]


@pytest.mark.skipif(NODE is None, reason="node is not on PATH")
def test_extension_registers_build_context_even_when_both_switches_are_off(tmp_path):
    """``build_context`` has no switch (T15): the two tool switches cannot hide it."""
    observed = run_extension(
        str(tmp_path), base_settings(enableSmartSearch=False, enableFindRelated=False)
    )
    assert [tool["name"] for tool in observed["tools"]] == ["build_context"]
    assert observed["servers"] == []


def test_extension_schema_declares_the_four_parameters():
    with open(PI_INDEX, encoding="utf-8") as handle:
        content = handle.read()
    match = re.search(r"const buildContextParams = Type\.Object\(\{(.*?)\n\}\);", content, re.S)
    assert match, "buildContextParams not found in the extension"
    block = match.group(1)
    for name in ("query", "max_tokens", "top_k", "scope"):
        assert re.search(rf"\b{name}\s*:", block), f"parameter {name} missing from buildContextParams"
    # Only top_k and scope are optional: query and max_tokens stay required.
    assert block.count("Type.Optional") == 2
    for required in ("query", "max_tokens"):
        assert not re.search(rf"{required}\s*:\s*Type\.Optional", block)


if __name__ == "__main__":
    pytest.main([__file__])