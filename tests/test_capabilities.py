"""The single capability resolver (product-evolution E7; S15, S17, S23, S7).

One catalogue, resolved once, feeding every surface: the resolution chain is
global settings -> workspace settings (inherited up the tree) -> environment,
with environment beating workspace beating workspace beating global; an absent
configuration keeps today's defaults byte for byte (all six tools published,
every existing refusal message unchanged); a typo never hides a tool; and the
per-session narrowing (``RHIZOMA_TOOL_DENY``) narrows one process only and
never edits a stored rule.

Every test runs against a temporary HOME and temporary workspaces: the resolver
never touches the real home, and no test writes outside its ``tmp_path``.
"""

import inspect
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
for _path in (REPO / "src", REPO / "tools" / "mcp", REPO / "tools" / "settings"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

import rhizoma.core.capabilities as capabilities  # noqa: E402

TOOL_ORDER = (
    "smart_search",
    "find_related",
    "build_context",
    "prospective_due",
    "transactive_who_knows",
    "schema_derive",
)

NEW_TOOLS = ("build_context", "prospective_due", "transactive_who_knows", "schema_derive")

# The shipped refusal text, verbatim, for the two tools that shipped with a
# switch: the resolver must not move a single byte of it.
SHIPPED_REFUSAL = {
    "smart_search": (
        "Tool 'smart_search' is disabled. Set RHIZOMA_ENABLE_SMART_SEARCH=true "
        'in the environment, or "enableSmartSearch": true in the plugin '
        "settings file, to load it."
    ),
    "find_related": (
        "Tool 'find_related' is disabled. Set RHIZOMA_ENABLE_FIND_RELATED=true "
        'in the environment, or "enableFindRelated": true in the plugin '
        "settings file, to load it."
    ),
}


def _env(home, **extra):
    """An isolated environment: the temporary HOME, plus any explicit knobs."""
    env = {"HOME": str(home)}
    env.update(extra)
    return env


def _write_json(path, document):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(document), encoding="utf-8")


# ---------------------------------------------------------------------------
# The public API, pinned as documented in the module docstring.
# ---------------------------------------------------------------------------


def test_public_api_signatures_are_pinned():
    """(a) the enabled tool names for a workspace, and (b) the full report,
    with the documented signatures; the error type is a ValueError so every
    surface that already refuses a ValueError refuses this too."""
    assert str(inspect.signature(capabilities.enabled_tool_names)) == "(workspace=None, env=None)"
    assert str(inspect.signature(capabilities.resolve_report)) == "(workspace=None, env=None)"
    assert str(inspect.signature(capabilities.is_tool_enabled)) == "(name, workspace=None, env=None)"
    assert str(inspect.signature(capabilities.resolve_tool)) == "(name, workspace=None, env=None)"
    assert str(inspect.signature(capabilities.resolve_workspace)) == "(env=None)"
    assert str(inspect.signature(capabilities.denied_tool_names)) == "(env=None)"
    assert str(inspect.signature(capabilities.contract_fingerprint)) == "()"
    # The candidate-expansion pair (product-evolution E3b, S13/S15): the same
    # shape as the tool pair, for the capability switch.
    assert str(inspect.signature(capabilities.resolve_candidate_expansion)) == "(workspace=None, env=None)"
    assert str(inspect.signature(capabilities.is_candidate_expansion_enabled)) == "(workspace=None, env=None)"
    # The model-placement pair (product-evolution E12, S21): the same shape as
    # the tool pair, for the capability switch.
    assert str(inspect.signature(capabilities.resolve_model_placement)) == "(workspace=None, env=None)"
    assert str(inspect.signature(capabilities.is_model_placement_enabled)) == "(workspace=None, env=None)"
    # The output-guardrail pair (product-evolution E13, S23(f)): the same shape
    # as the tool pair, for the capability switch.
    assert str(inspect.signature(capabilities.resolve_output_guardrail)) == "(workspace=None, env=None)"
    assert str(inspect.signature(capabilities.is_output_guardrail_enabled)) == "(workspace=None, env=None)"
    assert issubclass(capabilities.CapabilitiesError, ValueError)
    # The docstring documents the two caller questions the task names.
    doc = capabilities.__doc__ or ""
    assert "enabled_tool_names" in doc and "resolve_report" in doc


# ---------------------------------------------------------------------------
# The catalogue: declared once, in declaration order.
# ---------------------------------------------------------------------------


def test_the_catalogue_declares_six_tools_and_the_local_only_switch():
    assert capabilities.TOOL_ORDER == TOOL_ORDER
    assert capabilities.TOOL_SWITCHES == {
        "smart_search": "RHIZOMA_ENABLE_SMART_SEARCH",
        "find_related": "RHIZOMA_ENABLE_FIND_RELATED",
        "build_context": "RHIZOMA_ENABLE_BUILD_CONTEXT",
        "prospective_due": "RHIZOMA_ENABLE_PROSPECTIVE_DUE",
        "transactive_who_knows": "RHIZOMA_ENABLE_TRANSACTIVE_WHO_KNOWS",
        "schema_derive": "RHIZOMA_ENABLE_SCHEMA_DERIVE",
    }
    # The legacy spellings stay exactly the two shipped entries (S4): the four
    # new tools never had a pre-rename spelling, so none is invented.
    assert capabilities.TOOL_SWITCHES_LEGACY == {
        "smart_search": "JAI_CTX_ENABLE_SMART_SEARCH",
        "find_related": "JAI_CTX_ENABLE_FIND_RELATED",
    }
    assert capabilities.TOOL_SETTINGS_KEYS == {
        "smart_search": "enableSmartSearch",
        "find_related": "enableFindRelated",
        "build_context": "enableBuildContext",
        "prospective_due": "enableProspectiveDue",
        "transactive_who_knows": "enableTransactiveWhoKnows",
        "schema_derive": "enableSchemaDerive",
    }
    # keyword_index has no shipped switch (a constructor flag only), so it is
    # deliberately absent from the catalogue; local_only is the one capability
    # switch the shipped surfaces already read.
    assert capabilities.LOCAL_ONLY_CAPABILITY == "local_only"
    assert capabilities.LOCAL_ONLY_ENV_CHAIN == ("RHIZOMA_LOCAL_ONLY", "JAI_CTX_LOCAL_ONLY")
    assert capabilities.LOCAL_ONLY_SETTINGS_KEY == "localOnly"
    assert "keyword_index" not in capabilities.TOOL_SWITCHES


def test_the_mcp_server_derives_its_switch_tables_from_the_resolver():
    """No duplicated literal entries: the MCP module's tables are the
    resolver's tables, so the pin in test_tool_loading.py asserts one source."""
    import rhizoma_mcp as mcp

    assert mcp.TOOL_SWITCHES == capabilities.TOOL_SWITCHES
    assert mcp.TOOL_SWITCHES_LEGACY == capabilities.TOOL_SWITCHES_LEGACY
    assert mcp.TOOL_SETTINGS_KEYS == capabilities.TOOL_SETTINGS_KEYS
    assert mcp.TOOL_ORDER == capabilities.TOOL_ORDER


# ---------------------------------------------------------------------------
# No configuration anywhere: today's defaults, byte for byte.
# ---------------------------------------------------------------------------


def test_no_configuration_publishes_all_six_in_declaration_order(tmp_path):
    home = tmp_path / "home"
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    env = _env(home)

    assert capabilities.enabled_tool_names(workspace=str(workspace), env=env) == list(TOOL_ORDER)
    report = capabilities.resolve_report(workspace=str(workspace), env=env)
    assert set(report) == {
        "workspace_root",
        "files_considered",
        "capabilities",
        "denied",
        "tools_published",
        "offline",
    }
    assert report["tools_published"] == list(TOOL_ORDER)
    assert report["denied"] == []
    assert report["offline"] is False
    tools = [entry for entry in report["capabilities"] if entry["kind"] == "tool"]
    assert len(tools) == 6
    for entry in tools:
        assert entry["enabled"] is True
        assert entry["source"] == "default"
        assert entry["source_path"] is None
    # The local-only switch defaults off and says so.
    local_only = [e for e in report["capabilities"] if e["name"] == "local_only"][0]
    assert local_only["enabled"] is False
    assert local_only["source"] == "default"
    # The global chain was considered in order and none existed.
    considered = report["files_considered"]
    globals_ = [f for f in considered if f["kind"] == "global"]
    assert [f["path"] for f in globals_] == [
        str(home / ".pi" / "agent" / "rhizoma.json"),
        str(home / ".pi" / "agent" / "jai-context-retrieval.json"),
        str(home / ".pi" / "agent" / "smart-retrieval.json"),
    ]
    assert all(f["existed"] is False for f in globals_)
    # The workspace walk ran from the workspace directory itself.
    workspace_files = [f for f in considered if f["kind"] == "workspace"]
    assert workspace_files[0]["path"] == str(workspace / ".rhizoma.json")
    assert workspace_files[0]["existed"] is False


def test_importing_the_resolver_resolves_nothing_and_writes_nothing(tmp_path):
    """Inert by default (S7): a bare import of the module performs no file
    access and leaves no trace under the HOME it was pointed at."""
    home = tmp_path / "home"
    home.mkdir()
    proc = subprocess.run(
        [sys.executable, "-c", "import capabilities; print(capabilities.CONTRACT_KIND)"],
        capture_output=True,
        text=True,
        env={"HOME": str(home), "PYTHONPATH": str(REPO / "src")},
        cwd=str(tmp_path),
    )
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.strip() == "rhizoma.capabilities"
    assert list(home.iterdir()) == []


def test_a_missing_file_is_not_an_error_and_a_missing_override_is_not_either(tmp_path):
    home = tmp_path / "home"
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    # An override pointing at a file that does not exist resolves to the
    # defaults instead of raising: absence is never an error.
    report = capabilities.resolve_report(
        workspace=str(workspace),
        env=_env(home, RHIZOMA_SETTINGS=str(tmp_path / "absent.json")),
    )
    assert report["tools_published"] == list(TOOL_ORDER)
    globals_ = [f for f in report["files_considered"] if f["kind"] == "global"]
    assert [f["path"] for f in globals_] == [str(tmp_path / "absent.json")]


# ---------------------------------------------------------------------------
# The resolution chain: environment beats workspace beats global.
# ---------------------------------------------------------------------------


def test_environment_beats_workspace(tmp_path):
    home = tmp_path / "home"
    workspace = tmp_path / "workspace"
    _write_json(workspace / ".rhizoma.json", {"enableSmartSearch": False})
    env = _env(home)
    # The workspace file alone disables the tool.
    report = capabilities.resolve_report(workspace=str(workspace), env=env)
    entry = [e for e in report["capabilities"] if e["name"] == "smart_search"][0]
    assert entry["enabled"] is False
    assert entry["source"] == "workspace"
    assert entry["source_path"] == str(workspace / ".rhizoma.json")
    # The environment beats it.
    report = capabilities.resolve_report(
        workspace=str(workspace), env=_env(home, RHIZOMA_ENABLE_SMART_SEARCH="true")
    )
    entry = [e for e in report["capabilities"] if e["name"] == "smart_search"][0]
    assert entry["enabled"] is True
    assert entry["source"] == "env"
    assert entry["source_path"] == "RHIZOMA_ENABLE_SMART_SEARCH"


def test_environment_beats_global(tmp_path):
    home = tmp_path / "home"
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    _write_json(
        home / ".pi" / "agent" / "rhizoma.json", {"enableSmartSearch": False}
    )
    env = _env(home)
    report = capabilities.resolve_report(workspace=str(workspace), env=env)
    entry = [e for e in report["capabilities"] if e["name"] == "smart_search"][0]
    assert entry["enabled"] is False
    assert entry["source"] == "global"
    assert entry["source_path"] == str(home / ".pi" / "agent" / "rhizoma.json")
    report = capabilities.resolve_report(
        workspace=str(workspace), env=_env(home, RHIZOMA_ENABLE_SMART_SEARCH="true")
    )
    entry = [e for e in report["capabilities"] if e["name"] == "smart_search"][0]
    assert entry["enabled"] is True
    assert entry["source"] == "env"


def test_workspace_beats_global(tmp_path):
    home = tmp_path / "home"
    workspace = tmp_path / "workspace"
    _write_json(home / ".pi" / "agent" / "rhizoma.json", {"enableSmartSearch": True})
    _write_json(workspace / ".rhizoma.json", {"enableSmartSearch": False})
    report = capabilities.resolve_report(workspace=str(workspace), env=_env(home))
    entry = [e for e in report["capabilities"] if e["name"] == "smart_search"][0]
    assert entry["enabled"] is False
    assert entry["source"] == "workspace"
    # The other direction: the workspace re-enables what the global turned off.
    _write_json(workspace / ".rhizoma.json", {"enableSmartSearch": True})
    report = capabilities.resolve_report(workspace=str(workspace), env=_env(home))
    entry = [e for e in report["capabilities"] if e["name"] == "smart_search"][0]
    assert entry["enabled"] is True
    assert entry["source"] == "workspace"


def test_the_env_head_beats_the_legacy_spelling_and_a_legacy_alone_still_works(tmp_path):
    """PRESERVE (S4): the shipped head-over-legacy rule and the legacy
    fallback are untouched by the resolver."""
    home = tmp_path / "home"
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    env = _env(home)
    report = capabilities.resolve_report(
        workspace=str(workspace),
        env=_env(home, RHIZOMA_ENABLE_SMART_SEARCH="false", JAI_CTX_ENABLE_SMART_SEARCH="true"),
    )
    entry = [e for e in report["capabilities"] if e["name"] == "smart_search"][0]
    assert entry["enabled"] is False  # the head wins
    report = capabilities.resolve_report(
        workspace=str(workspace), env=_env(home, JAI_CTX_ENABLE_FIND_RELATED="false")
    )
    entry = [e for e in report["capabilities"] if e["name"] == "find_related"][0]
    assert entry["enabled"] is False  # the legacy spelling still removes it
    assert entry["source"] == "env"
    assert entry["source_path"] == "JAI_CTX_ENABLE_FIND_RELATED"


def test_a_workspace_file_is_inherited_by_subdirectories(tmp_path):
    """The nearest ``.rhizoma.json`` above the workspace wins, so a subdirectory
    inherits its parent's rule (S17 absorbed)."""
    home = tmp_path / "home"
    root = tmp_path / "repo"
    _write_json(root / ".rhizoma.json", {"enableFindRelated": False})
    deep = root / "src" / "nested" / "dir"
    deep.mkdir(parents=True)
    report = capabilities.resolve_report(workspace=str(deep), env=_env(home))
    entry = [e for e in report["capabilities"] if e["name"] == "find_related"][0]
    assert entry["enabled"] is False
    assert entry["source"] == "workspace"
    assert entry["source_path"] == str(root / ".rhizoma.json")
    assert report["workspace_root"] == str(deep)
    # The walk considered the deeper directories first, and the file that
    # decided is the one the walk stopped at.
    considered = [f for f in report["files_considered"] if f["kind"] == "workspace"]
    assert considered[0]["path"] == str(deep / ".rhizoma.json")
    assert considered[0]["existed"] is False
    decided = [f for f in considered if f["existed"]]
    assert [f["path"] for f in decided] == [str(root / ".rhizoma.json")]


def test_the_global_chain_falls_back_to_the_legacy_files(tmp_path):
    home = tmp_path / "home"
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    _write_json(
        home / ".pi" / "agent" / "jai-context-retrieval.json", {"enableSmartSearch": False}
    )
    report = capabilities.resolve_report(workspace=str(workspace), env=_env(home))
    entry = [e for e in report["capabilities"] if e["name"] == "smart_search"][0]
    assert entry["enabled"] is False
    assert entry["source"] == "global"
    assert entry["source_path"] == str(home / ".pi" / "agent" / "jai-context-retrieval.json")


def test_the_settings_override_replaces_the_global_chain(tmp_path):
    home = tmp_path / "home"
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    override = tmp_path / "settings.json"
    _write_json(override, {"enableSmartSearch": False})
    report = capabilities.resolve_report(
        workspace=str(workspace), env=_env(home, RHIZOMA_SETTINGS=str(override))
    )
    entry = [e for e in report["capabilities"] if e["name"] == "smart_search"][0]
    assert entry["enabled"] is False
    assert entry["source"] == "global"
    assert entry["source_path"] == str(override)
    globals_ = [f for f in report["files_considered"] if f["kind"] == "global"]
    assert [f["path"] for f in globals_] == [str(override)]


# ---------------------------------------------------------------------------
# The four new switches: default on, disable like the two shipped ones.
# ---------------------------------------------------------------------------


def test_the_four_new_switches_default_on_and_disable_via_environment(tmp_path):
    home = tmp_path / "home"
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    env = _env(home)
    assert capabilities.enabled_tool_names(workspace=str(workspace), env=env) == list(TOOL_ORDER)
    for name in NEW_TOOLS:
        variable = capabilities.TOOL_SWITCHES[name]
        report = capabilities.resolve_report(
            workspace=str(workspace), env=_env(home, **{variable: "false"})
        )
        entry = [e for e in report["capabilities"] if e["name"] == name][0]
        assert entry["enabled"] is False
        assert entry["source"] == "env"
        assert entry["source_path"] == variable
        assert name not in report["tools_published"]
        # The other five stay published.
        assert len(report["tools_published"]) == 5


def test_the_four_new_switches_disable_via_their_settings_keys(tmp_path):
    home = tmp_path / "home"
    workspace = tmp_path / "workspace"
    _write_json(
        workspace / ".rhizoma.json",
        {capabilities.TOOL_SETTINGS_KEYS[name]: False for name in NEW_TOOLS},
    )
    report = capabilities.resolve_report(workspace=str(workspace), env=_env(home))
    published = report["tools_published"]
    assert published == ["smart_search", "find_related"]
    for name in NEW_TOOLS:
        entry = [e for e in report["capabilities"] if e["name"] == name][0]
        assert entry["enabled"] is False
        assert entry["source"] == "workspace"
        assert entry["source_path"] == str(workspace / ".rhizoma.json")


def test_null_settings_values_fall_through_to_the_next_layer(tmp_path):
    """``null`` is absence, not a decision (the shipped rule): a global file
    that holds nulls emits no decision and the default keeps the tool."""
    home = tmp_path / "home"
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    _write_json(
        home / ".pi" / "agent" / "rhizoma.json",
        {"enableSmartSearch": None, "localOnly": None},
    )
    report = capabilities.resolve_report(workspace=str(workspace), env=_env(home))
    entry = [e for e in report["capabilities"] if e["name"] == "smart_search"][0]
    assert entry["enabled"] is True
    assert entry["source"] == "default"
    local_only = [e for e in report["capabilities"] if e["name"] == "local_only"][0]
    assert local_only["enabled"] is False
    assert local_only["source"] == "default"


# ---------------------------------------------------------------------------
# The typo rule: never hide a tool on a typo.
# ---------------------------------------------------------------------------


def test_a_typo_in_an_environment_switch_keeps_the_tool_and_warns(tmp_path, capsys):
    home = tmp_path / "home"
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    report = capabilities.resolve_report(
        workspace=str(workspace), env=_env(home, RHIZOMA_ENABLE_SMART_SEARCH="flase")
    )
    entry = [e for e in report["capabilities"] if e["name"] == "smart_search"][0]
    assert entry["enabled"] is True
    assert "smart_search" in report["tools_published"]
    err = capsys.readouterr().err
    assert "RHIZOMA_ENABLE_SMART_SEARCH" in err
    assert "flase" in err
    assert "Keeping smart_search enabled." in err
    # The accepted spellings are named, the shipped list.
    for spelling in sorted(capabilities.SWITCH_ON | capabilities.SWITCH_OFF):
        assert spelling in err


def test_a_typo_in_a_file_switch_keeps_the_tool_and_warns(tmp_path, capsys):
    home = tmp_path / "home"
    workspace = tmp_path / "workspace"
    _write_json(workspace / ".rhizoma.json", {"enableSmartSearch": "flase"})
    report = capabilities.resolve_report(workspace=str(workspace), env=_env(home))
    entry = [e for e in report["capabilities"] if e["name"] == "smart_search"][0]
    assert entry["enabled"] is True
    err = capsys.readouterr().err
    assert "enableSmartSearch" in err
    assert "Keeping smart_search enabled." in err


# ---------------------------------------------------------------------------
# Per-session narrowing: narrows this process only, never edits a rule.
# ---------------------------------------------------------------------------


def test_tool_deny_narrows_only_its_process_and_writes_nothing(tmp_path):
    home = tmp_path / "home"
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    env = _env(home)
    rule_file = workspace / ".rhizoma.json"
    _write_json(rule_file, {"enableFindRelated": False})
    before = rule_file.read_bytes()

    denied_env = _env(home, RHIZOMA_TOOL_DENY="schema_derive,smart_search")
    report = capabilities.resolve_report(workspace=str(workspace), env=denied_env)
    assert report["denied"] == ["schema_derive", "smart_search"]
    assert "schema_derive" not in report["tools_published"]
    assert "smart_search" not in report["tools_published"]
    # find_related was already disabled by the stored rule, not by the session.
    assert report["tools_published"] == ["build_context", "prospective_due", "transactive_who_knows"]
    for name in ("schema_derive", "smart_search"):
        entry = [e for e in report["capabilities"] if e["name"] == name][0]
        assert entry["enabled"] is False
        assert entry["source"] == "session"
        assert entry["source_path"] == "RHIZOMA_TOOL_DENY"
    # The stored rule is untouched: narrowing never edits it.
    assert rule_file.read_bytes() == before

    # Another process (another env) is unaffected.
    report = capabilities.resolve_report(workspace=str(workspace), env=env)
    assert report["denied"] == []
    assert report["tools_published"] == [
        "smart_search", "build_context", "prospective_due", "transactive_who_knows",
        "schema_derive",
    ]


def test_an_unknown_name_in_the_deny_list_is_a_warning_not_a_crash(tmp_path, capsys):
    home = tmp_path / "home"
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    report = capabilities.resolve_report(
        workspace=str(workspace),
        env=_env(home, RHIZOMA_TOOL_DENY="schema_derive,bogus,,find_related"),
    )
    assert report["denied"] == ["schema_derive", "find_related"]
    err = capsys.readouterr().err
    assert "bogus" in err
    assert "RHIZOMA_TOOL_DENY" in err
    # The known names still take effect.
    assert "find_related" not in report["tools_published"]


def test_denied_tool_names_parses_only_the_session_variable(tmp_path):
    home = tmp_path / "home"
    assert capabilities.denied_tool_names(env=_env(home)) == []
    assert capabilities.denied_tool_names(
        env=_env(home, RHIZOMA_TOOL_DENY="schema_derive")
    ) == ["schema_derive"]
    # A blank value is absence, not a decision.
    assert capabilities.denied_tool_names(env=_env(home, RHIZOMA_TOOL_DENY="  ")) == []


# ---------------------------------------------------------------------------
# Malformed files: loud, documented, naming the path.
# ---------------------------------------------------------------------------


def test_a_malformed_workspace_file_raises_naming_the_path(tmp_path):
    home = tmp_path / "home"
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    bad = workspace / ".rhizoma.json"
    bad.write_text("{not json", encoding="utf-8")
    with pytest.raises(capabilities.CapabilitiesError) as raised:
        capabilities.resolve_report(workspace=str(workspace), env=_env(home))
    assert str(bad) in str(raised.value)


def test_a_malformed_global_file_raises_naming_the_path(tmp_path):
    home = tmp_path / "home"
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    bad = home / ".pi" / "agent" / "rhizoma.json"
    bad.parent.mkdir(parents=True)
    bad.write_text("[1, 2, 3]", encoding="utf-8")  # valid JSON, wrong shape
    with pytest.raises(capabilities.CapabilitiesError) as raised:
        capabilities.resolve_report(workspace=str(workspace), env=_env(home))
    assert str(bad) in str(raised.value)
    assert "JSON object" in str(raised.value)


def test_a_malformed_file_beyond_the_winner_is_never_read(tmp_path):
    """The chain resolves to the first existing file: a malformed legacy file
    after the winner is outside the resolution path and stays unread."""
    home = tmp_path / "home"
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    _write_json(home / ".pi" / "agent" / "rhizoma.json", {"enableSmartSearch": True})
    (home / ".pi" / "agent" / "smart-retrieval.json").write_text("{broken", encoding="utf-8")
    report = capabilities.resolve_report(workspace=str(workspace), env=_env(home))
    entry = [e for e in report["capabilities"] if e["name"] == "smart_search"][0]
    assert entry["enabled"] is True


# ---------------------------------------------------------------------------
# The local-only capability switch.
# ---------------------------------------------------------------------------


def test_local_only_resolves_across_the_chain_and_defaults_off(tmp_path):
    home = tmp_path / "home"
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    env = _env(home)
    report = capabilities.resolve_report(workspace=str(workspace), env=env)
    assert report["offline"] is False

    report = capabilities.resolve_report(
        workspace=str(workspace), env=_env(home, RHIZOMA_LOCAL_ONLY="true")
    )
    assert report["offline"] is True
    entry = [e for e in report["capabilities"] if e["name"] == "local_only"][0]
    assert entry["enabled"] is True
    assert entry["source"] == "env"
    assert entry["source_path"] == "RHIZOMA_LOCAL_ONLY"

    # The legacy spelling works, and the environment beats the workspace file.
    report = capabilities.resolve_report(
        workspace=str(workspace), env=_env(home, JAI_CTX_LOCAL_ONLY="on")
    )
    assert report["offline"] is True
    entry = [e for e in report["capabilities"] if e["name"] == "local_only"][0]
    assert entry["source_path"] == "JAI_CTX_LOCAL_ONLY"

    _write_json(workspace / ".rhizoma.json", {"localOnly": True})
    report = capabilities.resolve_report(workspace=str(workspace), env=env)
    assert report["offline"] is True
    entry = [e for e in report["capabilities"] if e["name"] == "local_only"][0]
    assert entry["source"] == "workspace"
    assert entry["source_path"] == str(workspace / ".rhizoma.json")

    report = capabilities.resolve_report(
        workspace=str(workspace), env=_env(home, RHIZOMA_LOCAL_ONLY="false")
    )
    assert report["offline"] is False
    entry = [e for e in report["capabilities"] if e["name"] == "local_only"][0]
    assert entry["source"] == "env"


def test_local_only_never_warns_and_a_typo_resolves_off(tmp_path, capsys):
    """The shipped asymmetry stays: local-only is off for every non-truthy
    value without raising or warning (provider_config.resolve_local_only)."""
    home = tmp_path / "home"
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    report = capabilities.resolve_report(
        workspace=str(workspace), env=_env(home, RHIZOMA_LOCAL_ONLY="banana")
    )
    assert report["offline"] is False
    assert capsys.readouterr().err == ""


# ---------------------------------------------------------------------------
# The candidate-expansion capability switch (product-evolution E3b, S13/S15).
# ---------------------------------------------------------------------------


def test_the_catalogue_declares_candidate_expansion_as_an_off_by_default_capability():
    """The declaration: one new-head variable (no legacy spelling is invented
    for a new knob, the E7 rule), one settings key, and a documented default
    of OFF -- the first capability whose default is off in the sense that
    enabling it changes retrieval (``local_only``'s off is the shipped guard
    status quo, not a feature default). It is a capability switch, not a
    published tool: it never appears in ``tools_published``."""
    assert capabilities.CANDIDATE_EXPANSION_CAPABILITY == "candidate_expansion"
    assert capabilities.CANDIDATE_EXPANSION_ENV_CHAIN == ("RHIZOMA_CANDIDATE_EXPANSION",)
    assert capabilities.CANDIDATE_EXPANSION_SETTINGS_KEY == "candidateExpansion"
    assert capabilities.CANDIDATE_EXPANSION_DEFAULT is False
    # Not a tool: no entry in any tool table.
    assert "candidate_expansion" not in capabilities.TOOL_SWITCHES
    assert "candidate_expansion" not in capabilities.TOOL_ORDER


def test_candidate_expansion_defaults_off_and_resolves_across_the_chain(tmp_path):
    home = tmp_path / "home"
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    env = _env(home)

    # No configuration anywhere: off, by the documented default.
    enabled, source, source_path = capabilities.resolve_candidate_expansion(
        workspace=str(workspace), env=env
    )
    assert enabled is False
    assert source == "default"
    assert source_path is None
    assert capabilities.is_candidate_expansion_enabled(
        workspace=str(workspace), env=env
    ) is False

    # The environment turns it on, head first.
    enabled, source, source_path = capabilities.resolve_candidate_expansion(
        workspace=str(workspace),
        env=_env(home, RHIZOMA_CANDIDATE_EXPANSION="true"),
    )
    assert enabled is True
    assert source == "env"
    assert source_path == "RHIZOMA_CANDIDATE_EXPANSION"
    # ...and off again on an explicit off spelling.
    enabled, source, _ = capabilities.resolve_candidate_expansion(
        workspace=str(workspace),
        env=_env(home, RHIZOMA_CANDIDATE_EXPANSION="off"),
    )
    assert enabled is False
    assert source == "env"

    # The workspace file decides (JSON boolean), and the environment beats it.
    _write_json(workspace / ".rhizoma.json", {"candidateExpansion": True})
    enabled, source, source_path = capabilities.resolve_candidate_expansion(
        workspace=str(workspace), env=env
    )
    assert enabled is True
    assert source == "workspace"
    assert source_path == str(workspace / ".rhizoma.json")
    enabled, source, _ = capabilities.resolve_candidate_expansion(
        workspace=str(workspace),
        env=_env(home, RHIZOMA_CANDIDATE_EXPANSION="false"),
    )
    assert enabled is False
    assert source == "env"

    # The global file decides too, and the workspace beats it.
    _write_json(workspace / ".rhizoma.json", {"candidateExpansion": False})
    _write_json(
        home / ".pi" / "agent" / "rhizoma.json", {"candidateExpansion": True}
    )
    enabled, source, _ = capabilities.resolve_candidate_expansion(
        workspace=str(workspace), env=env
    )
    assert enabled is False
    assert source == "workspace"


def test_candidate_expansion_null_is_absence_not_a_decision(tmp_path):
    """``null`` and an absent key fall through to the documented default, like
    every other switch (the shipped rule)."""
    home = tmp_path / "home"
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    _write_json(
        home / ".pi" / "agent" / "rhizoma.json", {"candidateExpansion": None}
    )
    enabled, source, source_path = capabilities.resolve_candidate_expansion(
        workspace=str(workspace), env=_env(home)
    )
    assert enabled is False
    assert source == "default"
    assert source_path is None


def test_candidate_expansion_typo_warns_and_falls_back_to_the_documented_default(tmp_path, capsys):
    """The rule E3b states and this test pins: a typo on any layer is reported
    on stderr naming the variable/key and the accepted spellings, and the
    capability resolves to its documented default -- for ``candidate_expansion``
    that is OFF. Tools keep the shipped rule (a typo never hides a tool);
    ``local_only`` keeps its shipped asymmetry (never warns)."""
    home = tmp_path / "home"
    workspace = tmp_path / "workspace"
    workspace.mkdir()

    report = capabilities.resolve_report(
        workspace=str(workspace),
        env=_env(home, RHIZOMA_CANDIDATE_EXPANSION="banana"),
    )
    entry = [
        e for e in report["capabilities"] if e["name"] == "candidate_expansion"
    ][0]
    assert entry["enabled"] is False  # the documented default, not on
    assert entry["source"] == "env"
    assert entry["source_path"] == "RHIZOMA_CANDIDATE_EXPANSION"
    err = capsys.readouterr().err
    assert "RHIZOMA_CANDIDATE_EXPANSION" in err
    assert "banana" in err
    assert "Keeping candidate_expansion off" in err
    for spelling in sorted(capabilities.SWITCH_ON | capabilities.SWITCH_OFF):
        assert spelling in err

    # A non-boolean in a settings file is the same typo rule.
    _write_json(workspace / ".rhizoma.json", {"candidateExpansion": "flase"})
    report = capabilities.resolve_report(workspace=str(workspace), env=_env(home))
    entry = [
        e for e in report["capabilities"] if e["name"] == "candidate_expansion"
    ][0]
    assert entry["enabled"] is False
    assert entry["source"] == "workspace"
    err = capsys.readouterr().err
    assert "candidateExpansion" in err
    assert "Keeping candidate_expansion off" in err


def test_candidate_expansion_appears_in_the_report_sorted_by_name(tmp_path):
    """The report's ``capabilities`` list carries both capability switches and
    stays sorted by name: ``candidate_expansion`` precedes ``local_only``, and
    neither is ever a published tool."""
    home = tmp_path / "home"
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    report = capabilities.resolve_report(workspace=str(workspace), env=_env(home))
    names = [entry["name"] for entry in report["capabilities"]]
    assert names == sorted(names)
    capabilities_ = [
        entry for entry in report["capabilities"] if entry["kind"] == "capability"
    ]
    assert [entry["name"] for entry in capabilities_] == [
        "candidate_expansion",
        "local_only",
        "model_placement",
        "output_guardrail",
    ]
    expansion = capabilities_[0]
    assert list(expansion) == [
        "name", "kind", "enabled", "source", "source_path", "subsumes",
    ]
    assert expansion["enabled"] is False
    assert expansion["source"] == "default"
    assert expansion["subsumes"] == []
    assert "candidate_expansion" not in report["tools_published"]
    # The model-placement entry (E12) carries the manifest-declared
    # subsumption; every other entry -- tool or capability -- carries an empty
    # list (additive: the existing key order is untouched).
    model_placement = capabilities_[2]
    assert model_placement["subsumes"] == list(
        capabilities.CAPABILITY_SUBSUMES[capabilities.MODEL_PLACEMENT_CAPABILITY]
    )
    for entry in report["capabilities"]:
        if entry["name"] != "model_placement":
            assert entry["subsumes"] == []


# ---------------------------------------------------------------------------
# The model-placement capability switch (product-evolution E12, S21).
# ---------------------------------------------------------------------------


def test_the_catalogue_declares_model_placement_as_an_off_by_default_capability():
    """The declaration: one new-head variable (no legacy spelling is invented
    for a new knob, the E7 rule), one settings key, and a documented default
    of OFF -- the second capability whose default is off (after
    ``candidate_expansion``). It is a capability switch, not a published tool,
    and it declares the manifest subsumption (S21): the deterministic
    placement decision procedures the model planner replaces when active --
    the exact shipped rule tokens its provenance carries, never an invented
    name."""
    assert capabilities.MODEL_PLACEMENT_CAPABILITY == "model_placement"
    assert capabilities.MODEL_PLACEMENT_ENV_CHAIN == ("RHIZOMA_MODEL_PLACEMENT",)
    assert capabilities.MODEL_PLACEMENT_SETTINGS_KEY == "modelPlacement"
    assert capabilities.MODEL_PLACEMENT_DEFAULT is False
    # Not a tool: no entry in any tool table.
    assert "model_placement" not in capabilities.TOOL_SWITCHES
    assert "model_placement" not in capabilities.TOOL_ORDER
    # The subsumption names only real, shipped rule tokens.
    assert capabilities.MODEL_PLACEMENT_SUBSUMES == (
        "memory_reflection.reflect",
        "memory_schema.derive_schemas",
        "memory_retention.classify_retention",
    )
    assert capabilities.CAPABILITY_SUBSUMES == {
        "model_placement": capabilities.MODEL_PLACEMENT_SUBSUMES,
    }


def test_model_placement_defaults_off_and_resolves_across_the_chain(tmp_path):
    home = tmp_path / "home"
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    env = _env(home)

    enabled, source, source_path = capabilities.resolve_model_placement(
        workspace=str(workspace), env=env
    )
    assert enabled is False
    assert source == "default"
    assert source_path is None
    assert capabilities.is_model_placement_enabled(
        workspace=str(workspace), env=env
    ) is False

    enabled, source, source_path = capabilities.resolve_model_placement(
        workspace=str(workspace),
        env=_env(home, RHIZOMA_MODEL_PLACEMENT="true"),
    )
    assert enabled is True
    assert source == "env"
    assert source_path == "RHIZOMA_MODEL_PLACEMENT"
    enabled, source, _ = capabilities.resolve_model_placement(
        workspace=str(workspace),
        env=_env(home, RHIZOMA_MODEL_PLACEMENT="off"),
    )
    assert enabled is False
    assert source == "env"

    _write_json(workspace / ".rhizoma.json", {"modelPlacement": True})
    enabled, source, source_path = capabilities.resolve_model_placement(
        workspace=str(workspace), env=env
    )
    assert enabled is True
    assert source == "workspace"
    assert source_path == str(workspace / ".rhizoma.json")
    enabled, source, _ = capabilities.resolve_model_placement(
        workspace=str(workspace),
        env=_env(home, RHIZOMA_MODEL_PLACEMENT="false"),
    )
    assert enabled is False
    assert source == "env"

    _write_json(workspace / ".rhizoma.json", {"modelPlacement": False})
    _write_json(
        home / ".pi" / "agent" / "rhizoma.json", {"modelPlacement": True}
    )
    enabled, source, _ = capabilities.resolve_model_placement(
        workspace=str(workspace), env=env
    )
    assert enabled is False
    assert source == "workspace"


def test_model_placement_null_is_absence_not_a_decision(tmp_path):
    """``null`` and an absent key fall through to the documented default, like
    every other switch (the shipped rule)."""
    home = tmp_path / "home"
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    _write_json(
        home / ".pi" / "agent" / "rhizoma.json", {"modelPlacement": None}
    )
    enabled, source, source_path = capabilities.resolve_model_placement(
        workspace=str(workspace), env=_env(home)
    )
    assert enabled is False
    assert source == "default"
    assert source_path is None


def test_model_placement_typo_warns_and_falls_back_to_the_documented_default(tmp_path, capsys):
    """The rule this switch states: a typo on any layer is reported on stderr
    naming the variable/key and the accepted spellings, and the capability
    resolves to its documented default -- for ``model_placement`` that is OFF.
    Tools keep the shipped rule (a typo never hides a tool); ``local_only``
    keeps its shipped asymmetry (never warns)."""
    home = tmp_path / "home"
    workspace = tmp_path / "workspace"
    workspace.mkdir()

    report = capabilities.resolve_report(
        workspace=str(workspace),
        env=_env(home, RHIZOMA_MODEL_PLACEMENT="banana"),
    )
    entry = [e for e in report["capabilities"] if e["name"] == "model_placement"][0]
    assert entry["enabled"] is False  # the documented default, not on
    assert entry["source"] == "env"
    assert entry["source_path"] == "RHIZOMA_MODEL_PLACEMENT"
    err = capsys.readouterr().err
    assert "RHIZOMA_MODEL_PLACEMENT" in err
    assert "banana" in err
    assert "Keeping model_placement off" in err
    for spelling in sorted(capabilities.SWITCH_ON | capabilities.SWITCH_OFF):
        assert spelling in err

    _write_json(workspace / ".rhizoma.json", {"modelPlacement": "flase"})
    report = capabilities.resolve_report(workspace=str(workspace), env=_env(home))
    entry = [e for e in report["capabilities"] if e["name"] == "model_placement"][0]
    assert entry["enabled"] is False
    assert entry["source"] == "workspace"
    err = capsys.readouterr().err
    assert "modelPlacement" in err
    assert "Keeping model_placement off" in err


# ---------------------------------------------------------------------------
# The output-guardrail capability switch (product-evolution E13, S23(f)).
# ---------------------------------------------------------------------------


def test_the_catalogue_declares_output_guardrail_as_an_off_by_default_capability():
    """The declaration: one new-head variable (no legacy spelling is invented
    for a new knob, the E7 rule), one settings key, and a documented default
    of OFF -- the third capability whose default is off (after
    ``candidate_expansion`` and ``model_placement``). It is a capability
    switch, not a published tool, and it subsumes nothing."""
    assert capabilities.OUTPUT_GUARDRAIL_CAPABILITY == "output_guardrail"
    assert capabilities.OUTPUT_GUARDRAIL_ENV_CHAIN == ("RHIZOMA_OUTPUT_GUARDRAIL",)
    assert capabilities.OUTPUT_GUARDRAIL_SETTINGS_KEY == "outputGuardrail"
    assert capabilities.OUTPUT_GUARDRAIL_DEFAULT is False
    # Not a tool: no entry in any tool table.
    assert "output_guardrail" not in capabilities.TOOL_SWITCHES
    assert "output_guardrail" not in capabilities.TOOL_ORDER
    # Subsumes nothing: the guardrail is additive hygiene, never a replacement.
    assert capabilities.CAPABILITY_SUBSUMES.get("output_guardrail", ()) == ()


def test_output_guardrail_defaults_off_and_resolves_across_the_chain(tmp_path):
    home = tmp_path / "home"
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    env = _env(home)

    enabled, source, source_path = capabilities.resolve_output_guardrail(
        workspace=str(workspace), env=env
    )
    assert enabled is False
    assert source == "default"
    assert source_path is None
    assert capabilities.is_output_guardrail_enabled(
        workspace=str(workspace), env=env
    ) is False

    enabled, source, source_path = capabilities.resolve_output_guardrail(
        workspace=str(workspace),
        env=_env(home, RHIZOMA_OUTPUT_GUARDRAIL="true"),
    )
    assert enabled is True
    assert source == "env"
    assert source_path == "RHIZOMA_OUTPUT_GUARDRAIL"
    enabled, source, _ = capabilities.resolve_output_guardrail(
        workspace=str(workspace),
        env=_env(home, RHIZOMA_OUTPUT_GUARDRAIL="off"),
    )
    assert enabled is False
    assert source == "env"

    _write_json(workspace / ".rhizoma.json", {"outputGuardrail": True})
    enabled, source, source_path = capabilities.resolve_output_guardrail(
        workspace=str(workspace), env=env
    )
    assert enabled is True
    assert source == "workspace"
    assert source_path == str(workspace / ".rhizoma.json")
    enabled, source, _ = capabilities.resolve_output_guardrail(
        workspace=str(workspace),
        env=_env(home, RHIZOMA_OUTPUT_GUARDRAIL="false"),
    )
    assert enabled is False
    assert source == "env"

    _write_json(workspace / ".rhizoma.json", {"outputGuardrail": False})
    _write_json(
        home / ".pi" / "agent" / "rhizoma.json", {"outputGuardrail": True}
    )
    enabled, source, _ = capabilities.resolve_output_guardrail(
        workspace=str(workspace), env=env
    )
    assert enabled is False
    assert source == "workspace"


def test_output_guardrail_null_is_absence_not_a_decision(tmp_path):
    """``null`` and an absent key fall through to the documented default, like
    every other switch (the shipped rule)."""
    home = tmp_path / "home"
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    _write_json(
        home / ".pi" / "agent" / "rhizoma.json", {"outputGuardrail": None}
    )
    enabled, source, source_path = capabilities.resolve_output_guardrail(
        workspace=str(workspace), env=_env(home)
    )
    assert enabled is False
    assert source == "default"
    assert source_path is None


def test_output_guardrail_typo_warns_and_falls_back_to_the_documented_default(tmp_path, capsys):
    """The rule this switch states: a typo on any layer is reported on stderr
    naming the variable/key and the accepted spellings, and the capability
    resolves to its documented default -- for ``output_guardrail`` that is OFF."""
    home = tmp_path / "home"
    workspace = tmp_path / "workspace"
    workspace.mkdir()

    report = capabilities.resolve_report(
        workspace=str(workspace),
        env=_env(home, RHIZOMA_OUTPUT_GUARDRAIL="banana"),
    )
    entry = [e for e in report["capabilities"] if e["name"] == "output_guardrail"][0]
    assert entry["enabled"] is False  # the documented default, not on
    assert entry["source"] == "env"
    assert entry["source_path"] == "RHIZOMA_OUTPUT_GUARDRAIL"
    err = capsys.readouterr().err
    assert "RHIZOMA_OUTPUT_GUARDRAIL" in err
    assert "banana" in err
    assert "Keeping output_guardrail off" in err
    for spelling in sorted(capabilities.SWITCH_ON | capabilities.SWITCH_OFF):
        assert spelling in err

    _write_json(workspace / ".rhizoma.json", {"outputGuardrail": "flase"})
    report = capabilities.resolve_report(workspace=str(workspace), env=_env(home))
    entry = [e for e in report["capabilities"] if e["name"] == "output_guardrail"][0]
    assert entry["enabled"] is False
    assert entry["source"] == "workspace"
    err = capsys.readouterr().err
    assert "outputGuardrail" in err
    assert "Keeping output_guardrail off" in err


def test_output_guardrail_is_never_a_published_tool_and_subsumes_nothing(tmp_path):
    """The guardrail is a capability switch, not a published tool, and it
    subsumes nothing: turning it on changes no published tool and no other
    capability's declaration."""
    home = tmp_path / "home"
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    env = _env(home)
    report = capabilities.resolve_report(workspace=str(workspace), env=env)
    assert report["tools_published"] == list(TOOL_ORDER)
    entry = [e for e in report["capabilities"] if e["name"] == "output_guardrail"][0]
    assert entry["kind"] == "capability"
    assert entry["enabled"] is False
    assert entry["subsumes"] == []
    report_on = capabilities.resolve_report(
        workspace=str(workspace), env=_env(home, RHIZOMA_OUTPUT_GUARDRAIL="true")
    )
    assert report_on["tools_published"] == list(TOOL_ORDER)
    entry_on = [e for e in report_on["capabilities"] if e["name"] == "output_guardrail"][0]
    assert entry_on["enabled"] is True
    assert entry_on["subsumes"] == []


def test_subsumes_is_additive_and_never_a_permission_grant(tmp_path):
    """S21: the manifest declares what an active planner subsumes, resolved by
    the same resolution as S15 -- but the router still only reports what is
    offered. Subsumption never removes or disables a published tool, and it is
    declared whether the switch is on or off."""
    home = tmp_path / "home"
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    env = _env(home)
    report = capabilities.resolve_report(workspace=str(workspace), env=env)
    assert report["tools_published"] == list(TOOL_ORDER)
    model_placement = [
        e for e in report["capabilities"] if e["name"] == "model_placement"
    ][0]
    assert model_placement["enabled"] is False  # the documented default
    assert model_placement["subsumes"] == list(capabilities.MODEL_PLACEMENT_SUBSUMES)
    # Turning it on changes nothing about what is published.
    report_on = capabilities.resolve_report(
        workspace=str(workspace), env=_env(home, RHIZOMA_MODEL_PLACEMENT="true")
    )
    assert report_on["tools_published"] == list(TOOL_ORDER)
    model_on = [
        e for e in report_on["capabilities"] if e["name"] == "model_placement"
    ][0]
    assert model_on["enabled"] is True
    assert model_on["subsumes"] == list(capabilities.MODEL_PLACEMENT_SUBSUMES)
    # Every other entry carries an empty subsumes list.
    for entry in report["capabilities"]:
        if entry["name"] != "model_placement":
            assert entry["subsumes"] == []


# ---------------------------------------------------------------------------
# The workspace override and the contract fingerprint.
# ---------------------------------------------------------------------------


def test_rhizoma_workspace_overrides_the_process_cwd(tmp_path):
    home = tmp_path / "home"
    workspace = tmp_path / "workspace"
    _write_json(workspace / ".rhizoma.json", {"enableSchemaDerive": False})
    report = capabilities.resolve_report(env=_env(home, RHIZOMA_WORKSPACE=str(workspace)))
    assert report["workspace_root"] == str(workspace)
    entry = [e for e in report["capabilities"] if e["name"] == "schema_derive"][0]
    assert entry["enabled"] is False
    assert entry["source"] == "workspace"


def test_the_contract_fingerprint_is_stable_and_over_the_documented_input():
    """sha256 over the canonical catalogue description, serialized with
    ``json.dumps(..., sort_keys=True, separators=(",", ":"))`` -- the exact
    input documented in the module docstring."""
    import hashlib

    fingerprint = capabilities.contract_fingerprint()
    assert fingerprint == capabilities.contract_fingerprint()
    assert len(fingerprint) == 64
    recomputed = hashlib.sha256(
        json.dumps(
            capabilities.canonical_catalog_description(),
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()
    assert fingerprint == recomputed
    # The canonical description covers the whole catalogue: every tool with
    # its env head, legacy spelling and settings key, plus the capability
    # switch and the accepted spellings.
    description = capabilities.canonical_catalog_description()
    assert description["version"] == capabilities.CATALOG_VERSION
    assert [t["name"] for t in description["tools"]] == list(TOOL_ORDER)
    for tool in description["tools"]:
        assert tool["env"] == capabilities.TOOL_SWITCHES[tool["name"]]
        assert tool["legacy_env"] == capabilities.TOOL_SWITCHES_LEGACY.get(tool["name"])
        assert tool["settings_key"] == capabilities.TOOL_SETTINGS_KEYS[tool["name"]]
    assert description["capabilities"][0]["name"] == "local_only"
    assert description["capabilities"][0]["env_chain"] == list(capabilities.LOCAL_ONLY_ENV_CHAIN)
    # The candidate-expansion capability switch is part of the canonical input
    # (product-evolution E3b): its chain, settings key and off default are all
    # declared, so a change to the declaration changes the fingerprint.
    assert [c["name"] for c in description["capabilities"]] == [
        "local_only",
        "candidate_expansion",
        "model_placement",
        "output_guardrail",
    ]
    expansion = description["capabilities"][1]
    assert expansion["kind"] == "capability"
    assert expansion["env_chain"] == ["RHIZOMA_CANDIDATE_EXPANSION"]
    assert expansion["settings_key"] == "candidateExpansion"
    assert expansion["default"] is False
    # The model-placement capability switch (E12, S21) is part of the canonical
    # input: its chain, settings key, off default and declared subsumption are
    # all declared, so a change to the declaration changes the fingerprint.
    model_placement = description["capabilities"][2]
    assert model_placement["kind"] == "capability"
    assert model_placement["env_chain"] == ["RHIZOMA_MODEL_PLACEMENT"]
    assert model_placement["settings_key"] == "modelPlacement"
    assert model_placement["default"] is False
    assert model_placement["subsumes"] == list(capabilities.MODEL_PLACEMENT_SUBSUMES)
    # The output-guardrail capability switch (E13, S23(f)) is part of the
    # canonical input: its chain, settings key and off default are all declared,
    # so a change to the declaration changes the fingerprint.
    output_guardrail = description["capabilities"][3]
    assert output_guardrail["kind"] == "capability"
    assert output_guardrail["env_chain"] == ["RHIZOMA_OUTPUT_GUARDRAIL"]
    assert output_guardrail["settings_key"] == "outputGuardrail"
    assert output_guardrail["default"] is False
    assert output_guardrail["subsumes"] == []


# ---------------------------------------------------------------------------
# The settings bridge: the four new keys, appended last, null emits nothing.
# ---------------------------------------------------------------------------


def test_the_bridge_maps_the_four_new_keys_beside_the_switch_family():
    sys.path.insert(0, str(REPO / "tools" / "settings"))
    import settings_bridge

    new_keys = [
        "enableBuildContext",
        "enableProspectiveDue",
        "enableTransactiveWhoKnows",
        "enableSchemaDerive",
    ]
    mapping = list(settings_bridge.MAPPING)
    # Beside the switch family (the `localOnly` precedent): the four keys sit
    # immediately after the two shipped tool flags and before `rhizomaMode`, so
    # the position-pinned tail of older installs cannot move.
    anchor = mapping.index("enableFindRelated")
    assert mapping[anchor + 1 : anchor + 5] == new_keys
    # The candidate-expansion capability switch (E3b) sits beside the family
    # too -- after the four tool switches, before `rhizomaMode` -- so the
    # position-pinned tail of older installs still cannot move.
    assert mapping[anchor + 5] == "candidateExpansion"
    assert mapping[anchor + 6] == "rhizomaMode"
    # The pinned tail is intact: mode, legacy mode, then the two write paths,
    # the keyword-index opt-in (P3b), and the Engram bound opt-in (s6-backlog
    # T1) appended last of all -- the appended-last family the bridge's
    # MAPPING comment documents.
    assert mapping[-6:] == [
        "rhizomaMode", "jaiContextMode", "jaiWikiPath", "jaiSidecarPath",
        "keywordIndex", "engramBound",
    ]
    for key, tool in zip(new_keys, NEW_TOOLS):
        assert settings_bridge.MAPPING[key] == capabilities.TOOL_SWITCHES[tool]
        assert settings_bridge.SCHEMA[key] == {"type": "boolean", "nullable": True}
        assert not settings_bridge.is_forbidden_key(key)
    # The capability switch: one variable, the same nullable-boolean shape, and
    # the resolver's declared key.
    assert (
        settings_bridge.MAPPING["candidateExpansion"]
        == "RHIZOMA_CANDIDATE_EXPANSION"
    )
    assert settings_bridge.SCHEMA["candidateExpansion"] == {
        "type": "boolean",
        "nullable": True,
    }
    assert not settings_bridge.is_forbidden_key("candidateExpansion")


def test_the_bridge_converts_candidate_expansion_and_null_emits_nothing(tmp_path):
    """E3b: the settings key maps to the resolver's variable; `true`/`false`
    print as the spellings the resolver accepts; null and absent emit nothing,
    so the documented default (off) holds."""
    bridge = REPO / "tools" / "settings" / "settings_bridge.py"

    def run(document):
        path = tmp_path / "settings.json"
        path.write_text(json.dumps(document), encoding="utf-8")
        return subprocess.run(
            [sys.executable, str(bridge), str(path)],
            capture_output=True,
            text=True,
            cwd=str(REPO),
        )

    result = run({"candidateExpansion": True})
    assert result.returncode == 0, result.stderr
    assert result.stdout.splitlines() == ["RHIZOMA_CANDIDATE_EXPANSION=true"]
    result = run({"candidateExpansion": False})
    assert result.returncode == 0, result.stderr
    assert result.stdout.splitlines() == ["RHIZOMA_CANDIDATE_EXPANSION=false"]
    result = run({"candidateExpansion": None})
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == ""
    result = run({"candidateExpansion": "yes"})
    assert result.returncode == 1
    assert "must be a boolean" in result.stderr


def test_the_bridge_converts_the_new_keys_and_null_emits_nothing(tmp_path):
    bridge = REPO / "tools" / "settings" / "settings_bridge.py"

    def run(document):
        path = tmp_path / "settings.json"
        path.write_text(json.dumps(document), encoding="utf-8")
        return subprocess.run(
            [sys.executable, str(bridge), str(path)],
            capture_output=True,
            text=True,
            cwd=str(REPO),
        )

    result = run({"enableBuildContext": False, "enableSchemaDerive": True})
    assert result.returncode == 0, result.stderr
    assert result.stdout.splitlines() == [
        "RHIZOMA_ENABLE_BUILD_CONTEXT=false",
        "RHIZOMA_ENABLE_SCHEMA_DERIVE=true",
    ]
    result = run({key: None for key in capabilities.TOOL_SETTINGS_KEYS.values()})
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == ""
    result = run({"enableProspectiveDue": "false"})
    assert result.returncode == 1
    assert "must be a boolean" in result.stderr


# ---------------------------------------------------------------------------
# PRESERVE: the shipped refusal text is untouched.
# ---------------------------------------------------------------------------


def test_the_shipped_refusal_text_is_byte_identical(tmp_path):
    home = tmp_path / "home"
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    env = _env(home, RHIZOMA_ENABLE_SMART_SEARCH="false", JAI_CTX_ENABLE_FIND_RELATED="false")
    import rhizoma_mcp as mcp

    assert mcp.disabled_tool_error("smart_search") == SHIPPED_REFUSAL["smart_search"]
    assert mcp.disabled_tool_error("find_related") == SHIPPED_REFUSAL["find_related"]
    # With no configuration anywhere, nothing is refused and everything ships.
    clean = _env(home)
    assert mcp.enabled_tool_names(env=clean) == list(TOOL_ORDER)