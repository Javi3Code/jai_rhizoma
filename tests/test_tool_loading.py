#!/usr/bin/env python3
"""Pin the loadable-tool contract: one repository, tools that load or do not.

Spec: odd/tasks/jai-context-retrieval.md, task T2 (S1, S2, S5).

Three retrieval tools ship here — ``smart_search``, ``find_related`` and
``build_context`` (T15 / audit S6) — and the first two can be switched off
without touching the other, the server or the routing. ``build_context`` ships
**without a switch**: it is always loaded, like the server itself. Both
switched tools are **enabled by default**, so an install that never mentions a
switch publishes exactly the tools it published before plus ``build_context``:
same names, same descriptions, same server prefix and same result envelope.

Three further tools — ``prospective_due``, ``transactive_who_knows`` and
``schema_derive`` (P2, the memory-OS curation surface) — ship on the MCP server
**without a switch** either: they are pure, read-only and deterministic, so
the server publishes them alongside the retrieval tools. The Pi extension
keeps registering its own three tool definitions; the curation tools live on
the MCP server surface only.

One variable per switchable tool, named after it, with the legacy spelling as
the chain's second link (S4):

    smart_search  <->  RHIZOMA_ENABLE_SMART_SEARCH  (legacy JAI_CTX_ENABLE_SMART_SEARCH)  <->  enableSmartSearch
    find_related  <->  RHIZOMA_ENABLE_FIND_RELATED  (legacy JAI_CTX_ENABLE_FIND_RELATED)  <->  enableFindRelated

A disabled tool is *absent* from ``tools/list`` and a call to it is refused with a
message that names the switch — never a silent success and never a changed
description for the tool that stays.

The transport is exercised the way a client drives it: real subprocess, real
JSON-RPC over stdio, scrubbed environment (no credential, no cache file, provider
pinned to ``keyword``, both caches on ``-``), so nothing here spends quota, writes
outside the worktree or reads the real Engram DB.
"""

import json
import os
import shutil
import subprocess
import sys

import pytest

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _path in (os.path.join(REPO_ROOT, "src"), os.path.join(REPO_ROOT, "tools", "mcp")):
    if _path not in sys.path:
        sys.path.insert(0, _path)

import rhizoma_mcp as mcp  # noqa: E402

MCP_SERVER = os.path.join(REPO_ROOT, "tools", "mcp", "rhizoma_mcp.py")
BRIDGE = os.path.join(REPO_ROOT, "tools", "settings", "settings_bridge.py")
EXTENSION = os.path.join(REPO_ROOT, "pi", "rhizoma", "index.ts")

# The tools the MCP server publishes, in declaration order. ``build_context``
# (T15) and the three memory-OS curation tools (P2) have no switch, so they are
# always published.
MCP_TOOL_NAMES = [
    "smart_search",
    "find_related",
    "build_context",
    "prospective_due",
    "transactive_who_knows",
    "schema_derive",
]

# The tools the Pi extension registers itself (``index.ts`` carries its own
# tool definitions; the curation tools live on the MCP server surface only).
EXTENSION_TOOL_NAMES = ["smart_search", "find_related", "build_context"]

# Everything that could let the developer's own shell change what these tests
# observe: a credential, an endpoint, a cache path, or a switch left exported.
# The legacy prefixes stay in the scrub set: an exported legacy switch must not
# change what these tests observe either.
SCRUBBED_PREFIXES = ("NAN_", "JAI_CTX_", "RHIZOMA_", "OPENAI_", "SMART_RETRIEVAL_")


def server_env(extra=None):
    """A hermetic environment for the server: no credential, no disk, no switch."""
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


class Server:
    """One stdio MCP process, driven with JSON-RPC the way a client drives it."""

    def __init__(self, extra_env=None):
        self.process = subprocess.Popen(
            [sys.executable, MCP_SERVER],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
            env=server_env(extra_env),
        )
        self.stderr = ""
        self._next_id = 0
        self.request("initialize")

    def request(self, method, params=None):
        self._next_id += 1
        request_id = self._next_id
        message = {
            "jsonrpc": "2.0",
            "id": request_id,
            "method": method,
            "params": params or {},
        }
        self.process.stdin.write(json.dumps(message) + "\n")
        self.process.stdin.flush()
        while True:
            line = self.process.stdout.readline()
            if not line:
                raise EOFError(f"server closed stdout on {method}")
            try:
                payload = json.loads(line)
            except json.JSONDecodeError:
                continue  # a stray non-JSON line must not break the client
            if payload.get("id") == request_id:
                return payload

    def tools(self):
        return self.request("tools/list")["result"]["tools"]

    def tool_names(self):
        return [tool["name"] for tool in self.tools()]

    def call(self, name, arguments):
        return self.request(
            "tools/call", {"name": name, "arguments": arguments}
        )

    def stop(self):
        if self.process.poll() is None:
            self.process.terminate()
        self.process.wait(timeout=30)
        for stream in (self.process.stdin, self.process.stdout):
            if stream is not None:
                stream.close()
        if self.process.stderr is not None:
            self.stderr = self.process.stderr.read()
            self.process.stderr.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.stop()
        return False


def search_arguments():
    """A call that needs no Engram read: the pool is handed in."""
    return {
        "query": "test query",
        "top_k": 1,
        "keyword_results": [
            {"id": 1, "content": "test content", "keyword_score": 0.5}
        ],
    }


def related_arguments():
    """A call that needs no Engram read: content and corpus are handed in."""
    return {
        "obs_id": 1,
        "content": "test content",
        "corpus": [
            {"id": 1, "content": "test content"},
            {"id": 2, "content": "other content"},
        ],
        "top_k": 1,
    }


# --------------------------------------------------------------------------
# Default: an untouched install loads both tools, unchanged.
# --------------------------------------------------------------------------


def test_default_env_lists_both_tools_in_declaration_order():
    with Server() as server:
        assert server.tool_names() == MCP_TOOL_NAMES


def test_the_enabled_tools_keep_their_names_descriptions_and_schemas():
    """S5: the tool the user already runs must be the same tool."""
    with Server() as server:
        by_name = {tool["name"]: tool for tool in server.tools()}

    assert by_name["smart_search"]["description"] == mcp.SMART_SEARCH_DESCRIPTION
    assert by_name["find_related"]["description"] == mcp.FIND_RELATED_DESCRIPTION
    assert by_name["build_context"]["description"] == mcp.BUILD_CONTEXT_DESCRIPTION
    for name in MCP_TOOL_NAMES:
        assert by_name[name]["inputSchema"]["type"] == "object"
    assert by_name["smart_search"]["inputSchema"]["required"] == ["query"]
    assert by_name["find_related"]["inputSchema"]["required"] == ["obs_id"]
    assert by_name["build_context"]["inputSchema"]["required"] == ["query", "max_tokens"]
    assert set(by_name["smart_search"]["inputSchema"]["properties"]) == {
        "query",
        "top_k",
        "keyword_results",
        "scope",
    }
    assert set(by_name["find_related"]["inputSchema"]["properties"]) == {
        "obs_id",
        "content",
        "corpus",
        "top_k",
        "scope",
    }
    assert set(by_name["build_context"]["inputSchema"]["properties"]) == {
        "query",
        "max_tokens",
        "top_k",
        "scope",
    }


def test_the_result_envelope_is_unchanged_for_an_enabled_tool():
    with Server() as server:
        response = server.call("smart_search", search_arguments())

    result = response["result"]
    assert set(result) == {"content"}
    assert isinstance(result["content"], list) and len(result["content"]) == 1
    assert result["content"][0]["type"] == "text"
    assert isinstance(json.loads(result["content"][0]["text"]), list)


def test_an_explicit_true_loads_the_tool():
    with Server({"RHIZOMA_ENABLE_SMART_SEARCH": "true"}) as server:
        assert server.tool_names() == MCP_TOOL_NAMES


# --------------------------------------------------------------------------
# Disabled: the tool disappears from the list, the other one does not.
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    "variable, disabled, remaining",
    [
        ("RHIZOMA_ENABLE_SMART_SEARCH", "smart_search",
         ["find_related", "build_context", "prospective_due", "transactive_who_knows", "schema_derive"]),
        ("RHIZOMA_ENABLE_FIND_RELATED", "find_related",
         ["smart_search", "build_context", "prospective_due", "transactive_who_knows", "schema_derive"]),
    ],
)
def test_each_switch_disables_only_its_own_tool(variable, disabled, remaining):
    with Server({variable: "false"}) as server:
        assert server.tool_names() == remaining
        # The switched tool that stays is still callable, with its usual envelope.
        arguments = search_arguments() if remaining[0] == "smart_search" else related_arguments()
        assert "result" in server.call(remaining[0], arguments)


def test_both_switches_off_still_publishes_build_context():
    """``build_context`` (T15) has no switch: the two tool switches cannot hide it."""
    with Server(
        {
            "RHIZOMA_ENABLE_SMART_SEARCH": "false",
            "RHIZOMA_ENABLE_FIND_RELATED": "false",
        }
    ) as server:
        assert server.tool_names() == [
            "build_context",
            "prospective_due",
            "transactive_who_knows",
            "schema_derive",
        ]


@pytest.mark.parametrize("value", ["false", "FALSE", " false ", "0", "off", "no"])
def test_every_off_spelling_disables_the_tool(value):
    with Server({"RHIZOMA_ENABLE_SMART_SEARCH": value}) as server:
        assert server.tool_names() == [
            "find_related",
            "build_context",
            "prospective_due",
            "transactive_who_knows",
            "schema_derive",
        ]


@pytest.mark.parametrize("value", ["true", "TRUE", "1", "on", "yes"])
def test_every_on_spelling_keeps_the_tool(value):
    with Server({"RHIZOMA_ENABLE_SMART_SEARCH": value}) as server:
        assert server.tool_names() == MCP_TOOL_NAMES


@pytest.mark.parametrize(
    "variable",
    ["JAI_CTX_ENABLE_SMART_SEARCH", "JAI_CTX_ENABLE_FIND_RELATED"],
)
def test_preserve_the_legacy_switch_still_disables_the_tool(variable):
    """PRESERVE (S4): the pre-rename ``JAI_CTX_*`` spelling keeps working as
    the chain's second link — a legacy install that exported the old variable
    still retires its tool after the rename."""
    with Server({variable: "false"}) as server:
        disabled = "smart_search" if "SMART" in variable else "find_related"
        assert disabled not in server.tool_names()
        assert len(server.tool_names()) == len(MCP_TOOL_NAMES) - 1


def test_calling_a_disabled_tool_is_refused_with_a_clear_error():
    with Server({"RHIZOMA_ENABLE_SMART_SEARCH": "false"}) as server:
        response = server.call("smart_search", search_arguments())

    assert "result" not in response, response
    error = response["error"]
    assert error["code"] == -32603
    message = error["message"]
    # What the caller needs to act on: which tool, that it is disabled, and the
    # two names the switch has (the variable and the settings key).
    assert "smart_search" in message
    assert "disabled" in message
    assert "RHIZOMA_ENABLE_SMART_SEARCH" in message
    assert "enableSmartSearch" in message


def test_a_disabled_tool_is_refused_by_handle_call_directly():
    """The rejection belongs to the tool, not only to the stdio loop."""
    with pytest.raises(ValueError) as raised:
        mcp.handle_call(
            "find_related",
            related_arguments(),
            env={"RHIZOMA_ENABLE_FIND_RELATED": "false"},
        )
    assert "find_related" in str(raised.value)
    assert "RHIZOMA_ENABLE_FIND_RELATED" in str(raised.value)


def test_an_unrecognised_value_keeps_the_tool_and_says_so():
    """A typo must never look like a deliberate off: the tool stays and stderr says why."""
    with Server({"RHIZOMA_ENABLE_SMART_SEARCH": "flase"}) as server:
        assert server.tool_names() == MCP_TOOL_NAMES

    # Read after the process is gone: the warning is written when the list is
    # built, not at exit.
    assert "RHIZOMA_ENABLE_SMART_SEARCH" in server.stderr
    assert "flase" in server.stderr
    assert "enabled" in server.stderr


# --------------------------------------------------------------------------
# The switch surface itself: one variable per tool, no env mapping invented.
# --------------------------------------------------------------------------


def test_the_switches_are_one_variable_per_tool():
    # Generalised to all six published tools (product-evolution E7, S15):
    # one variable per tool, the exact contents pinned.
    assert mcp.TOOL_SWITCHES == {
        "smart_search": "RHIZOMA_ENABLE_SMART_SEARCH",
        "find_related": "RHIZOMA_ENABLE_FIND_RELATED",
        "build_context": "RHIZOMA_ENABLE_BUILD_CONTEXT",
        "prospective_due": "RHIZOMA_ENABLE_PROSPECTIVE_DUE",
        "transactive_who_knows": "RHIZOMA_ENABLE_TRANSACTIVE_WHO_KNOWS",
        "schema_derive": "RHIZOMA_ENABLE_SCHEMA_DERIVE",
    }
    # The legacy spelling stays as the chain's second link (S4): exactly the
    # two shipped entries, unchanged. The four newer tools never had a
    # pre-rename spelling, so none is invented.
    assert mcp.TOOL_SWITCHES_LEGACY == {
        "smart_search": "JAI_CTX_ENABLE_SMART_SEARCH",
        "find_related": "JAI_CTX_ENABLE_FIND_RELATED",
    }
    # The settings key behind each variable, so the refusal can name both. Same
    # key set: a tool added to one table and not the other would go unmentioned.
    assert set(mcp.TOOL_SETTINGS_KEYS) == set(mcp.TOOL_SWITCHES)
    assert mcp.TOOL_SETTINGS_KEYS == {
        "smart_search": "enableSmartSearch",
        "find_related": "enableFindRelated",
        "build_context": "enableBuildContext",
        "prospective_due": "enableProspectiveDue",
        "transactive_who_knows": "enableTransactiveWhoKnows",
        "schema_derive": "enableSchemaDerive",
    }
    # The published order is the declaration order, so a client sees a stable list.
    assert mcp.enabled_tool_names() == MCP_TOOL_NAMES


def test_only_a_disabled_switch_removes_a_tool():
    assert mcp.enabled_tool_names(env={}) == MCP_TOOL_NAMES
    assert "smart_search" not in mcp.enabled_tool_names(
        env={"RHIZOMA_ENABLE_SMART_SEARCH": "false"}
    )


def test_the_settings_schema_declares_both_switches_as_nullable_booleans():
    sys.path.insert(0, os.path.join(REPO_ROOT, "tools", "settings"))
    import settings_bridge

    for key, env_var in (
        ("enableSmartSearch", "RHIZOMA_ENABLE_SMART_SEARCH"),
        ("enableFindRelated", "RHIZOMA_ENABLE_FIND_RELATED"),
    ):
        assert settings_bridge.SCHEMA[key] == {"type": "boolean", "nullable": True}
        assert settings_bridge.MAPPING[key] == env_var


def test_the_bridge_converts_each_switch_to_its_variable(tmp_path):
    settings_path = str(tmp_path / "settings.json")
    with open(settings_path, "w", encoding="utf-8") as handle:
        json.dump({"enableSmartSearch": False, "enableFindRelated": True}, handle)
    result = subprocess.run(
        [sys.executable, BRIDGE, settings_path],
        capture_output=True,
        text=True,
        cwd=REPO_ROOT,
    )

    assert result.returncode == 0, result.stderr
    assert result.stdout.splitlines() == [
        "RHIZOMA_ENABLE_SMART_SEARCH=false",
        "RHIZOMA_ENABLE_FIND_RELATED=true",
    ]


# --------------------------------------------------------------------------
# The Pi extension registers only what is loaded.
# --------------------------------------------------------------------------

NODE = shutil.which("node")

# The extension imports `Type` from typebox; a standalone clone has no
# node_modules, so the harness supplies the stub the extension only uses to build
# parameter schemas.
TYPEBOX_STUB = """
const Type = new Proxy(function () {}, { get: () => Type, apply: () => ({}) });
export { Type };
"""

DRIVER = """
import { writeFileSync } from "node:fs";
import register from "./index.ts";

const tools = [];
const servers = [];
register({
  registerTool: (tool) =>
    tools.push({
      name: tool.name,
      description: tool.description,
      promptSnippet: tool.promptSnippet,
      hasParameters: Boolean(tool.parameters),
    }),
  registerMcpServer: (name, options) => servers.push({ name, options }),
});
writeFileSync(process.argv[2], JSON.stringify({ tools, servers }));
"""


def run_extension(work, settings, settings_env_var="RHIZOMA_SETTINGS"):
    """Run the extension's `register()` against a stub Pi and return what it did.

    The real bridge validates the settings file, so the harness exercises the
    same load path the host uses; only Pi itself is stubbed. `settings_env_var`
    names the settings-file env override the harness exports, so a PRESERVE
    test can drive the legacy `SMART_RETRIEVAL_SETTINGS` spelling.
    """
    os.makedirs(os.path.join(work, "node_modules", "typebox"), exist_ok=True)
    with open(
        os.path.join(work, "node_modules", "typebox", "package.json"),
        "w",
        encoding="utf-8",
    ) as handle:
        json.dump(
            {"name": "typebox", "version": "0.0.0", "type": "module", "main": "index.js"},
            handle,
        )
    with open(
        os.path.join(work, "node_modules", "typebox", "index.js"), "w", encoding="utf-8"
    ) as handle:
        handle.write(TYPEBOX_STUB)
    with open(os.path.join(work, "driver.mjs"), "w", encoding="utf-8") as handle:
        handle.write(DRIVER)
    with open(os.path.join(work, "index.ts"), "w", encoding="utf-8") as handle:
        handle.write(open(EXTENSION, encoding="utf-8").read())

    settings_path = os.path.join(work, "settings.json")
    with open(settings_path, "w", encoding="utf-8") as handle:
        json.dump(settings, handle)
    output_path = os.path.join(work, "registered.json")

    env = {
        key: value
        for key, value in os.environ.items()
        if not key.startswith(SCRUBBED_PREFIXES)
    }
    env[settings_env_var] = settings_path
    result = subprocess.run(
        [
            NODE,
            "--no-warnings",
            "--experimental-strip-types",
            os.path.join(work, "driver.mjs"),
            output_path,
        ],
        capture_output=True,
        text=True,
        cwd=work,
        env=env,
    )
    assert result.returncode == 0, result.stderr
    with open(output_path, encoding="utf-8") as handle:
        return json.load(handle)


def base_settings(**overrides):
    settings = {
        "enabled": True,
        "transport": "native",
        "repoRoot": REPO_ROOT,
    }
    settings.update(overrides)
    return settings


@pytest.mark.skipif(NODE is None, reason="node is not on PATH")
def test_extension_registers_all_three_tools_by_default(tmp_path):
    observed = run_extension(str(tmp_path), base_settings())
    assert [tool["name"] for tool in observed["tools"]] == EXTENSION_TOOL_NAMES
    assert observed["servers"] == []
    descriptions = {tool["name"]: tool["description"] for tool in observed["tools"]}
    assert descriptions["smart_search"] == mcp.SMART_SEARCH_DESCRIPTION
    assert descriptions["find_related"] == mcp.FIND_RELATED_DESCRIPTION
    assert descriptions["build_context"] == mcp.BUILD_CONTEXT_DESCRIPTION


@pytest.mark.skipif(NODE is None, reason="node is not on PATH")
@pytest.mark.parametrize(
    "overrides, expected",
    [
        ({"enableSmartSearch": False}, ["find_related", "build_context"]),
        ({"enableFindRelated": False}, ["smart_search", "build_context"]),
        ({"enableSmartSearch": None, "enableFindRelated": None}, EXTENSION_TOOL_NAMES),
    ],
)
def test_extension_registers_only_the_enabled_tools(tmp_path, overrides, expected):
    observed = run_extension(str(tmp_path), base_settings(**overrides))
    assert [tool["name"] for tool in observed["tools"]] == expected


@pytest.mark.skipif(NODE is None, reason="node is not on PATH")
def test_extension_still_registers_build_context_when_both_switches_are_off(tmp_path):
    """``build_context`` (T15) has no switch: the two tool switches cannot hide it."""
    observed = run_extension(
        str(tmp_path),
        base_settings(enableSmartSearch=False, enableFindRelated=False),
    )
    assert [tool["name"] for tool in observed["tools"]] == ["build_context"]
    assert observed["servers"] == []


@pytest.mark.skipif(NODE is None, reason="node is not on PATH")
def test_mcp_transport_registration_is_unchanged_and_carries_the_switches(tmp_path):
    """With transport=mcp the server is registered under the new `rhizoma`
    registration key, and the switches travel to it through the bridge's own
    environment."""
    observed = run_extension(
        str(tmp_path),
        base_settings(transport="mcp", enableFindRelated=False),
    )
    assert observed["tools"] == []
    assert len(observed["servers"]) == 1
    server = observed["servers"][0]
    assert server["name"] == "rhizoma"
    assert server["options"]["command"] == "python3"
    assert server["options"]["args"] == [os.path.join(REPO_ROOT, "tools", "mcp", "rhizoma_mcp.py")]
    assert server["options"]["exposure"] == "direct"
    assert server["options"]["env"]["RHIZOMA_ENABLE_FIND_RELATED"] == "false"
    assert "RHIZOMA_ENABLE_SMART_SEARCH" not in server["options"]["env"]


@pytest.mark.skipif(NODE is None, reason="node is not on PATH")
def test_preserve_the_legacy_settings_env_override_still_loads(tmp_path):
    """PRESERVE (S4): the pre-rename `SMART_RETRIEVAL_SETTINGS` override keeps
    working, behind the new `RHIZOMA_SETTINGS` override in the chain."""
    observed = run_extension(
        str(tmp_path),
        base_settings(),
        settings_env_var="SMART_RETRIEVAL_SETTINGS",
    )
    assert [tool["name"] for tool in observed["tools"]] == EXTENSION_TOOL_NAMES


@pytest.mark.skipif(NODE is None, reason="node is not on PATH")
def test_the_master_switch_still_registers_nothing(tmp_path):
    """PRESERVE: `enabled: false` keeps meaning "no tools, no server"."""
    observed = run_extension(str(tmp_path), base_settings(enabled=False))
    assert observed["tools"] == []
    assert observed["servers"] == []


if __name__ == "__main__":
    pytest.main([__file__])
