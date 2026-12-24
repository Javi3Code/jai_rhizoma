"""Phase-3 rebrand surface: Rhizoma. The addresses move, the tool names do not.

Spec: ``odd/tasks/rhizoma-rebrand.md``, task **T2** (S1, S2, S4).

T2 renames every surface that still carried the old ``jai-context-retrieval``
name — the Pi extension directory, the settings file chain, the MCP
registration key, the skill directory and frontmatter name — while the tools
the user actually calls stay exactly as they are:

- the six tool function names ``smart_search``, ``find_related``,
  ``build_context``, ``prospective_due``, ``transactive_who_knows`` and
  ``schema_derive``,
- the import paths ``smart_retrieval``, ``jai_context_retrieval`` and
  ``jai_cli``, which stay as re-export shims beside the Rhizoma modules,
- the settings keys ``enableSmartSearch`` and ``enableFindRelated``,
- the result contract.

The registration key is the one exception the rebrand makes: it moves to
``rhizoma`` (prefix ``mcp__rhizoma__``) because only the six tool function
names were frozen (L4). An existing install keeps its configuration through
the legacy fallbacks: the settings chain reads the pre-rename files when the
new one is absent, and the settings key ``jaiContextMode`` falls back to the
new ``rhizomaMode``.

These tests pin both halves. The renamed half fails on the pre-T2 tree (the
old addresses are still there); the contract half passes on the pre-T2 tree
and must keep passing, because a rename that moved a tool name would break the
tool that is running today.

Assertions that read README.md, the docs guide and the skill directory are
owned by tasks T5 (docs) and T3 (skill): they stay RED until those tasks land,
and that is expected. The docs guide and the skill directory are local-only
material (`docs/` and `.agents/` are git-ignored), so a published clone skips
those pins with a reason; every other pin runs unchanged in every environment.
Pure file reading plus imports of already-installed modules: no network, no
subprocess.
"""

import importlib
import json
import re
import sys
import pathlib

import pytest

REPO = pathlib.Path(__file__).resolve().parent.parent
README = REPO / "README.md"
GUIDE = REPO / "docs" / "rhizoma.md"
PI_README = REPO / "pi" / "rhizoma" / "README.md"
PI_SETTINGS_EXAMPLE = REPO / "pi" / "rhizoma" / "settings.example.json"
TOOLS_README = REPO / "tools" / "README.md"
SKILL = REPO / ".agents" / "skills" / "rhizoma-master" / "SKILL.md"
PYPROJECT = REPO / "pyproject.toml"
MCP_SERVER = REPO / "tools" / "mcp" / "rhizoma_mcp.py"
MCP_LEGACY_SHIM = REPO / "tools" / "mcp" / "jai_context_retrieval_mcp.py"
PI_INDEX = REPO / "pi" / "rhizoma" / "index.ts"

DISPLAY_NAME = "Rhizoma"
SYNC_COMMAND = "python3 tools/settings/sync_installed_extension.py"

# The six tool function names: frozen by the scope decision (S2/L3), never
# renamed by any rebrand task.
FROZEN_TOOL_NAMES = [
    "smart_search",
    "find_related",
    "build_context",
    "prospective_due",
    "transactive_who_knows",
    "schema_derive",
]


def _read(path: pathlib.Path) -> str:
    assert path.is_file(), f"{path.relative_to(REPO)} must exist"
    return path.read_text(encoding="utf-8")


def _require_local_guide():
    """`docs/` is git-ignored local material: a published clone carries no
    guide to pin, and the pin applies to the working tree."""
    if not GUIDE.is_file():
        pytest.skip(
            f"{GUIDE} is local-only material (git-ignored docs/) and absent "
            "in a published clone; the guide pin applies to the working tree"
        )


def _require_local_skill():
    """`.agents/` is git-ignored local material: a published clone carries no
    skill to pin, and the pin applies to the working tree."""
    if not SKILL.is_file():
        pytest.skip(
            f"{SKILL} is local-only material (git-ignored .agents/) and absent "
            "in a published clone; the skill pins apply to the working tree"
        )


def _frontmatter(text: str) -> dict:
    """Top-level `key: value` pairs of the leading --- block (no yaml dep)."""
    assert text.startswith("---\n"), "SKILL.md must open with a frontmatter block"
    end = text.find("\n---\n", 4)
    assert end != -1, "SKILL.md frontmatter block must be closed"
    fields = {}
    for line in text[4:end].splitlines():
        if not line or line[0] in " \t#":
            continue
        match = re.match(r"([\w-]+):\s*(.+)$", line)
        if match:
            fields.setdefault(match.group(1), match.group(2).strip().strip('"'))
    return fields


def _function_body(text: str, marker: str) -> str:
    """The body of one function, opening brace to closing brace, so a test can
    pin branch order inside a single function.

    The brace scanner skips single/double-quoted string literals, line
    comments (``//``) and block comments (``/* */``), so a brace inside a
    string or comment does not truncate or over-extend the extracted body.
    Template literals are skipped to their closing backtick; a ``${...}``
    interpolation carrying an unbalanced brace is not tracked (none exists in
    the pinned functions).
    """
    start = text.find(marker)
    assert start != -1, f"{marker!r} not found in the extension source"
    opening = text.find("{", start)
    assert opening != -1, f"{marker} has no opening brace"
    total = len(text)
    depth = 0
    pos = opening
    while pos < total:
        char = text[pos]
        nxt = text[pos + 1] if pos + 1 < total else ""
        if char == "/" and nxt == "/":
            while pos < total and text[pos] != "\n":
                pos += 1
            continue
        if char == "/" and nxt == "*":
            pos += 2
            while pos + 1 < total and not (
                text[pos] == "*" and text[pos + 1] == "/"
            ):
                pos += 1
            pos += 2
            continue
        if char in ("'", '"', "`"):
            quote = char
            pos += 1
            while pos < total and text[pos] != quote:
                if text[pos] == "\\":
                    pos += 1
                pos += 1
        elif char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                return text[opening : pos + 1]
        pos += 1
    raise AssertionError(f"{marker} has no closing brace")


def _settings_path_body(index_text: str) -> str:
    """The body of `settingsPath()`, so a test can pin the branch order."""
    return _function_body(index_text, "function settingsPath()")


# --- the rebrand half: the renamed addresses are the new ones ---


def test_readme_title_is_the_display_name():
    """The README the repository ships opens with the new display name.
    (T5 surface: stays RED until the docs task lands.)"""
    title = _read(README).splitlines()[0]
    assert title.startswith("# "), f"README must open with an H1, got {title!r}"
    assert DISPLAY_NAME in title, f"README H1 must name {DISPLAY_NAME!r}, got {title!r}"


def test_readme_explains_the_single_source_of_truth_section():
    """The README carries the single-source-of-truth facts (T5 surface).
    The section is written in English: the repository is the single source
    of truth, and the generated extension copy is refreshed with the sync
    command. The read/full mode detail is no longer in the README; the mode
    contract is pinned by
    ``test_rhizoma_mode_key_is_read_with_the_legacy_fallback`` instead."""
    text = _read(README)
    assert SYNC_COMMAND in text, (
        "README must document the generated-artifact sync command "
        f"{SYNC_COMMAND!r}"
    )
    assert "single source of truth" in text, (
        "README must state that the repository is the single source of truth"
    )
    for fact in (
        "RHIZOMA_",  # provider-neutral configuration family
        "smart_search",
        "find_related",
    ):
        assert fact in text, f"README must still document {fact!r}"


def test_guide_exists_and_covers_capabilities_and_frozen_contract():
    """`docs/rhizoma.md` is the concise guide, in Spanish.
    (T5 surface: stays RED until the docs task lands.)"""
    _require_local_guide()
    text = _read(GUIDE)
    assert DISPLAY_NAME in text, f"the guide must name {DISPLAY_NAME!r}"
    for capability in ("context_links", "provenance", "record_invalidations"):
        assert capability in text, f"the guide must cover {capability}()"
    for pin in ("smart_search", "find_related", "RHIZOMA_MODE", "RHIZOMA_"):
        assert pin in text, f"the guide must state the frozen contract: {pin!r}"
    assert "contrato" in text.lower(), "the guide states the frozen contract in Spanish"


def test_pi_readme_documents_switches_keys_and_sync():
    """The extension README carries the T2 settings surface (owned by T2)."""
    text = _read(PI_README)
    for mention in (
        "enableSmartSearch",
        "enableFindRelated",
        "rhizomaMode",
        "jaiContextMode",  # the legacy key stays documented
        "RHIZOMA_SETTINGS",
        "~/.pi/agent/rhizoma.json",
        "sync_installed_extension.py",
        "NAN_API_KEY",
    ):
        assert mention in text, f"pi/rhizoma/README.md must document {mention!r}"


def test_tools_readme_documents_rhizoma_registration_and_keys():
    """The tools README carries the new registration key and env family
    (owned by T2)."""
    text = _read(TOOLS_README)
    for mention in (
        '"rhizoma"',
        "mcp__rhizoma__",
        "RHIZOMA_",
        "JAI_CTX_",  # the legacy chain stays documented
        "sync_installed_extension.py",
        "enableSmartSearch",
        "enableFindRelated",
    ):
        assert mention in text, f"tools/README.md must document {mention!r}"


def test_skill_description_mentions_the_display_name():
    """(T3 surface: stays RED until the skill task lands.)"""
    _require_local_skill()
    fields = _frontmatter(_read(SKILL))
    assert DISPLAY_NAME in fields.get("description", ""), (
        "the skill description must mention the display name"
    )


def test_pyproject_description_mentions_the_display_name():
    text = _read(PYPROJECT)
    description = re.search(r'^description\s*=\s*"([^"]*)"', text, re.MULTILINE)
    assert description, "pyproject must declare a description"
    assert DISPLAY_NAME in description.group(1), (
        f"pyproject description must name {DISPLAY_NAME!r}, got {description.group(1)!r}"
    )


# --- the contract half: the renamed addresses are gone, the tools did not move ---


def test_distribution_name_is_rhizoma_and_the_import_paths_stay():
    """The distribution is `rhizoma`; the Rhizoma modules and the three legacy
    re-export shims all ship side by side."""
    text = _read(PYPROJECT)
    assert re.search(r'^name\s*=\s*"rhizoma"$', text, re.MULTILINE), (
        "the distribution name is `rhizoma` after the rebrand"
    )
    for module in ("rhizoma_core.py", "rhizoma_cli.py"):
        assert (REPO / "src" / module).is_file(), f"the module file src/{module} must exist"
    # The facade moved into the package (package architecture, T2/S2): the
    # same property -- the facade file ships -- against its new location.
    assert (REPO / "src" / "rhizoma" / "facade.py").is_file(), (
        "the facade file src/rhizoma/facade.py must exist"
    )
    for shim in ("smart_retrieval.py", "jai_context_retrieval.py", "jai_cli.py"):
        assert (REPO / "src" / shim).is_file(), (
            f"the legacy re-export shim src/{shim} must stay importable"
        )
    modules = re.search(r"py-modules\s*=\s*\[(.*?)\]", text, re.DOTALL)
    assert modules, "pyproject must keep its py-modules list"
    names = re.findall(r'"([^"]+)"', modules.group(1))
    for expected in (
        "rhizoma_core",
        "rhizoma_cli",
        "smart_retrieval",
        "jai_context_retrieval",
        "jai_cli",
    ):
        assert expected in names, f"py-modules must keep {expected!r} installable"
    # ``rhizoma`` ships as the declared package, not as a flat py-module.
    packages = re.search(r"^packages\s*=\s*\[(.*?)\]", text, re.DOTALL | re.MULTILINE)
    assert packages, "pyproject must declare its packages"
    package_names = re.findall(r'"([^"]+)"', packages.group(1))
    assert "rhizoma" in package_names, (
        "packages must keep 'rhizoma' installable"
    )


def test_module_alias_is_importable_beside_the_original():
    """Both legacy import paths answer, and neither replaces the other."""
    sys.path.insert(0, str(REPO / "src"))
    try:
        original = importlib.import_module("smart_retrieval")
        alias = importlib.import_module("jai_context_retrieval")
    finally:
        sys.path.remove(str(REPO / "src"))
    assert hasattr(original, "SmartRetrieval")
    assert hasattr(alias, "ContextRetrieval")


def test_old_addresses_are_gone():
    """T2 moved them: the old directories must not exist anymore. The legacy
    MCP server path STAYS as a documented compatibility shim.

    Scope note: these absence assertions read the working tree only. An
    installed host copy — or a stale pre-rename installed directory — is not
    visible from here, and this suite deliberately does not test live host
    state; keeping installed copies in sync is the responsibility of
    `tools/settings/sync_installed_extension.py` and `install.sh`.
    """
    assert (REPO / "pi" / "rhizoma").is_dir(), "the extension directory is pi/rhizoma now"
    assert not (REPO / "pi" / "jai-context-retrieval").exists(), (
        "the extension directory is pi/rhizoma now"
    )
    assert not (REPO / "pi" / "smart-retrieval").exists(), (
        "the pre-rename extension directory is gone"
    )
    assert not (REPO / "tools" / "mcp" / "smart_retrieval_mcp.py").exists(), (
        "the pre-rename MCP server file is gone"
    )
    assert MCP_LEGACY_SHIM.is_file(), (
        "the old MCP path tools/mcp/jai_context_retrieval_mcp.py stays as a "
        "documented compatibility shim"
    )
    assert not (
        REPO / ".agents" / "skills" / "jai-context-retrieval-master"
    ).exists(), "the skill directory is rhizoma-master now"
    assert not (
        REPO / ".agents" / "skills" / "smart-retrieval-master"
    ).exists(), "the pre-rename skill directory is gone"


def test_tool_names_and_server_prefix_are_unchanged():
    """The six tool names are frozen; the registration key is the one address
    the rebrand moves.

    The registration key `rhizoma` is what produces the `mcp__rhizoma__`
    prefix (L4): only the six tool function names were frozen, so the key
    moves — and every host config that referenced the old prefix is what the
    T7 host migration repairs, not this tree.
    """
    server = _read(MCP_SERVER)
    published = re.findall(
        r'"name"\s*:\s*"(smart_search|find_related|build_context|'
        r'prospective_due|transactive_who_knows|schema_derive)"',
        server,
    )
    assert sorted(set(published)) == sorted(FROZEN_TOOL_NAMES), (
        f"the MCP server must publish exactly the six frozen tool names, "
        f"got {sorted(set(published))}"
    )
    index = _read(PI_INDEX)
    for tool in ("smart_search", "find_related", "build_context"):
        assert f'name: "{tool}"' in index, f"the Pi extension must keep registering {tool!r}"
    assert 'pi.registerMcpServer("rhizoma"' in index, (
        "the MCP registration key is `rhizoma`, which is what produces "
        "the mcp__rhizoma__ prefix"
    )

    registration = _read(TOOLS_README)
    assert '"rhizoma"' in registration, (
        "the MCP registration key is `rhizoma`, which is what produces "
        "the mcp__rhizoma__ prefix"
    )
    assert "mcp__rhizoma__" in registration, (
        "the documented server prefix must be mcp__rhizoma__"
    )


def test_extension_and_mcp_server_paths_are_the_new_ones():
    """The extension points at the renamed MCP server file."""
    index = _read(PI_INDEX)
    assert "rhizoma_mcp.py" in index, (
        "the extension must spawn tools/mcp/rhizoma_mcp.py"
    )
    assert "jai_context_retrieval_mcp.py" not in index, (
        "the extension must not spawn the legacy shim; it stays a "
        "compatibility path for direct callers only"
    )
    assert MCP_SERVER.is_file(), "the renamed MCP server file must exist"


def test_skill_directory_and_name_are_renamed():
    """(T3 surface: stays RED until the skill task lands.)
    `tests/test_canonical_skills.py` pins the same pair."""
    _require_local_skill()
    assert SKILL.is_file(), "the skill directory is .agents/skills/rhizoma-master"
    fields = _frontmatter(_read(SKILL))
    assert fields.get("name") == "rhizoma-master", (
        f"the skill name must follow its directory, got {fields.get('name')!r}"
    )
    # The old habit still loads the skill: the pre-rename address stays a
    # trigger keyword in the description alongside the new name.
    assert "jai-context-retrieval" in fields.get("description", ""), (
        "the skill description must keep `jai-context-retrieval` as a trigger keyword"
    )


def test_settings_path_is_renamed_with_legacy_fallbacks():
    """The settings file is `~/.pi/agent/rhizoma.json`, and the pre-rename
    files keep working: the extension reads the new path first and falls back
    to `jai-context-retrieval.json`, then `smart-retrieval.json`, when the new
    one is absent, so an install that never migrated keeps its configuration
    (S4). The `RHIZOMA_SETTINGS` env override heads the chain, with the legacy
    `SMART_RETRIEVAL_SETTINGS` override after it."""
    text = _read(PI_README)
    assert "~/.pi/agent/rhizoma.json" in text, (
        "the settings path is ~/.pi/agent/rhizoma.json"
    )
    assert "RHIZOMA_SETTINGS" in text, "the RHIZOMA_SETTINGS override must be documented"
    index = _read(PI_INDEX)
    assert "rhizoma.json" in index, (
        "the extension must read ~/.pi/agent/rhizoma.json"
    )
    # The legacy constants must be live declarations pointing at the pre-rename
    # files, built from the agent directory path — not stray mentions in a
    # comment. Match on the stable semantic parts so a harmless reformat does
    # not break this guard, while removing or repointing the constant still does.
    for constant, legacy_file in (
        ("LEGACY_JAI_CONTEXT_SETTINGS", "jai-context-retrieval.json"),
        ("LEGACY_SMART_RETRIEVAL_SETTINGS", "smart-retrieval.json"),
    ):
        decl = re.search(rf"\b{constant}\s*=\s*([^;]+)", index)
        assert decl, f"the legacy constant {constant} must be declared"
        value = decl.group(1)
        assert legacy_file in value, (
            f"the legacy constant must point at ~/.pi/agent/{legacy_file}"
        )
        assert "path.join" in value or "AGENT_DIR" in value, (
            "the legacy constant must be built from the agent directory path"
        )
        assert constant in _settings_path_body(index), (
            f"settingsPath() must reference {constant}, so the fallback "
            "branch cannot be dead code"
        )


def test_settings_path_branch_order_is_pinned():
    """The settings precedence chain is pinned by branch position, not substring.

    `settingsPath()` resolves in exactly this order: the `RHIZOMA_SETTINGS`
    env override, the legacy `SMART_RETRIEVAL_SETTINGS` override, the new
    settings file, the pre-rename `jai-context-retrieval.json`, the
    pre-rename `smart-retrieval.json`, then the bundled example. A future edit
    that drops, reorders, or duplicates a branch — or returns early before the
    env checks — would silently change which settings file a migrated install
    reads. The test pins this three ways: each branch's first occurrence must
    be found and appear in order, no `return` may precede the env override,
    and each file branch must carry exactly one guard (no duplicated branch).
    """
    body = _settings_path_body(_read(PI_INDEX))
    branches = [
        ("new env override", r"process\.env\.RHIZOMA_SETTINGS"),
        ("legacy env override", r"process\.env\.SMART_RETRIEVAL_SETTINGS"),
        ("new settings file", r"\bUSER_SETTINGS\b"),
        ("legacy jai-context-retrieval file", r"\bLEGACY_JAI_CONTEXT_SETTINGS\b"),
        ("legacy smart-retrieval file", r"\bLEGACY_SMART_RETRIEVAL_SETTINGS\b"),
        ("bundled example", r"\bBUNDLED_SETTINGS\b"),
    ]
    positions = []
    for label, pattern in branches:
        match = re.search(pattern, body)
        assert match, f"settingsPath() must keep the {label} branch"
        positions.append(match.start())
    assert positions == sorted(positions), (
        "settingsPath() precedence must be new env override -> legacy env "
        "override -> new file -> legacy jai-context-retrieval file -> legacy "
        "smart-retrieval file -> bundled example, got "
        + ", ".join(f"{label} at {pos}" for (label, _), pos in zip(branches, positions))
    )
    # No early return before the env overrides: a return ahead of them would
    # change which settings file a host reads while the order check stayed
    # green.
    env_pos = re.search(r"process\.env\.RHIZOMA_SETTINGS", body).start()
    assert "return" not in body[:env_pos], (
        "settingsPath() must not return before the env override checks"
    )
    # Every branch must be a live branch, not a dead mention, and each file
    # branch must be a single guard: a duplicated existsSync/return for the
    # same file would mean a dead or reordered branch the position check alone
    # would not catch.
    assert body.count("existsSync(USER_SETTINGS)") == 1
    assert body.count("return USER_SETTINGS") == 1
    assert body.count("existsSync(LEGACY_JAI_CONTEXT_SETTINGS)") == 1
    assert body.count("return LEGACY_JAI_CONTEXT_SETTINGS") == 1
    assert body.count("existsSync(LEGACY_SMART_RETRIEVAL_SETTINGS)") == 1
    assert body.count("return LEGACY_SMART_RETRIEVAL_SETTINGS") == 1
    assert body.count("return BUNDLED_SETTINGS") == 1


def test_rhizoma_mode_key_is_read_with_the_legacy_fallback():
    """The settings key `jaiContextMode` becomes `rhizomaMode`, read with a
    legacy fallback so an existing settings file keeps working (S4). The
    bundled example ships both keys as null, so a fresh install emits nothing
    for either and the legacy file keeps the bridge mapping intact."""
    index = _read(PI_INDEX)
    assert "rhizomaMode" in index, "the extension must read the rhizomaMode key"
    # The three exact strings of the legacy fallback exist only in loadSettings():
    # the guard, the legacy read, and the assignment that puts the legacy value
    # into the new key.
    assert "settings.rhizomaMode == null" in index and (
        "settings.jaiContextMode != null" in index
    ), "the extension must fall back to the legacy jaiContextMode key"
    assert "settings.rhizomaMode = settings.jaiContextMode" in index, (
        "the extension must read the legacy value into rhizomaMode"
    )
    example = json.loads(_read(PI_SETTINGS_EXAMPLE))
    assert "rhizomaMode" in example and example["rhizomaMode"] is None, (
        "the bundled example must ship rhizomaMode as null"
    )
    assert "jaiContextMode" in example and example["jaiContextMode"] is None, (
        "the bundled example must keep the legacy jaiContextMode as null"
    )
    # The bridge is the single mapping: both keys print RHIZOMA_MODE, and the
    # legacy key keeps its pinned position (fifth from last -- the
    # keyword-index opt-in is appended after the two write paths, then the
    # Engram bound opt-in) so line-order guards of older installs do not move.
    sys.path.insert(0, str(REPO / "tools" / "settings"))
    try:
        import settings_bridge
    finally:
        sys.path.remove(str(REPO / "tools" / "settings"))
    assert settings_bridge.MAPPING["rhizomaMode"] == "RHIZOMA_MODE"
    assert settings_bridge.MAPPING["jaiContextMode"] == "RHIZOMA_MODE"
    assert list(settings_bridge.MAPPING)[-5] == "jaiContextMode", (
        "jaiContextMode stays the fifth-from-last mapped key"
    )
    assert settings_bridge.SCHEMA["rhizomaMode"]["enum"] == ["read", "full"]


def test_frozen_half_the_six_tool_names_and_the_instrumented_path():
    """The frozen half: the six tool function names and the instrumented
    execution path they share. The result envelope itself is pinned by
    `tests/test_tool_loading.py` and `tests/test_fusion_contract.py`; here the
    names and the entry points are the contract."""
    sys.path.insert(0, str(REPO / "src"))
    sys.path.insert(0, str(REPO / "tools" / "mcp"))
    try:
        import rhizoma_mcp as mcp
    finally:
        sys.path.remove(str(REPO / "tools" / "mcp"))
        sys.path.remove(str(REPO / "src"))
    assert list(mcp.TOOLS) == FROZEN_TOOL_NAMES, (
        f"the MCP server publishes the six frozen tool names in order, got "
        f"{list(mcp.TOOLS)}"
    )
    for name in ("run_smart_search", "run_find_related", "run_build_context"):
        assert hasattr(mcp, name), f"the instrumented entry point {name} must stay"
    index = _read(PI_INDEX)
    for tool in ("smart_search", "find_related", "build_context"):
        assert f'name: "{tool}"' in index, (
            f"the native extension must keep registering {tool!r}"
        )
    assert "enableSmartSearch" in index and "enableFindRelated" in index, (
        "the tool-side settings keys stay byte-identical"
    )