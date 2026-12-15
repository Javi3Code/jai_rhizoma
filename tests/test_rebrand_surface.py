"""Phase-2 rebrand surface: the addresses move, the tool names do not.

Spec: ``odd/tasks/jai-context-retrieval-rename.md``, task **T1** (S0, S1).

T1 renames every surface that still carried the old ``smart-retrieval`` name —
the distribution, the Pi extension directory, the MCP server file, the skill
directory and frontmatter name, and the settings file — while the tools the
user actually calls stay exactly as they are:

- the tool function names ``smart_search`` and ``find_related``,
- the import path ``smart_retrieval`` and the parallel module alias
  ``jai_context_retrieval``,
- the MCP server registration key ``smart_retrieval`` and therefore the
  ``mcp__smart_retrieval__`` prefix,
- the ten-key result contract and every environment variable name.

These tests pin both halves. The renamed half fails on the pre-T1 tree (the
old addresses are still there); the contract half passes on the pre-T1 tree
and must keep passing, because a rename that moved a tool name or the
registration key would break the tool that is running today: the frozen tool
names, import paths and registration key outrank the rebrand. Pure file reading
plus two imports of already-installed modules: no network, no subprocess.
"""

import importlib
import re
import sys
import pathlib

REPO = pathlib.Path(__file__).resolve().parent.parent
README = REPO / "README.md"
GUIDE = REPO / "docs" / "jai-context-retrieval.md"
PI_README = REPO / "pi" / "jai-context-retrieval" / "README.md"
TOOLS_README = REPO / "tools" / "README.md"
SKILL = REPO / ".agents" / "skills" / "jai-context-retrieval-master" / "SKILL.md"
PYPROJECT = REPO / "pyproject.toml"
MCP_SERVER = REPO / "tools" / "mcp" / "jai_context_retrieval_mcp.py"
PI_INDEX = REPO / "pi" / "jai-context-retrieval" / "index.ts"

DISPLAY_NAME = "JAI Context Retrieval"
SYNC_COMMAND = "python3 tools/settings/sync_installed_extension.py"


def _read(path: pathlib.Path) -> str:
    assert path.is_file(), f"{path.relative_to(REPO)} must exist"
    return path.read_text(encoding="utf-8")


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


def _settings_path_body(index_text: str) -> str:
    """The body of `settingsPath()` in the extension source, opening brace to
    closing brace, so a test can pin the branch order.

    The brace scanner skips single/double-quoted string literals, line
    comments (``//``) and block comments (``/* */``), so a brace inside a
    string or comment does not truncate or over-extend the extracted body.
    Template literals are skipped to their closing backtick; a ``${...}``
    interpolation carrying an unbalanced brace is not tracked (none exists in
    ``settingsPath()``).
    """
    marker = "function settingsPath()"
    start = index_text.find(marker)
    assert start != -1, (
        f"settingsPath() not found in the extension source "
        f"(looking for {marker!r})"
    )
    opening = index_text.find("{", start)
    assert opening != -1, "settingsPath() has no opening brace"
    total = len(index_text)
    depth = 0
    pos = opening
    while pos < total:
        char = index_text[pos]
        nxt = index_text[pos + 1] if pos + 1 < total else ""
        if char == "/" and nxt == "/":
            while pos < total and index_text[pos] != "\n":
                pos += 1
            continue
        if char == "/" and nxt == "*":
            pos += 2
            while pos + 1 < total and not (
                index_text[pos] == "*" and index_text[pos + 1] == "/"
            ):
                pos += 1
            pos += 2
            continue
        if char in ("'", '"', "`"):
            quote = char
            pos += 1
            while pos < total and index_text[pos] != quote:
                if index_text[pos] == "\\":
                    pos += 1
                pos += 1
        elif char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                return index_text[opening : pos + 1]
        pos += 1
    raise AssertionError("settingsPath() has no closing brace")


# --- the rebrand half: the renamed addresses are the new ones ---


def test_readme_title_is_the_display_name():
    """The README the repository ships opens with the new display name."""
    title = _read(README).splitlines()[0]
    assert title.startswith("# "), f"README must open with an H1, got {title!r}"
    assert DISPLAY_NAME in title, f"README H1 must name {DISPLAY_NAME!r}, got {title!r}"


def test_readme_explains_the_single_source_of_truth_section():
    """One short Spanish section carries the facts, and only facts."""
    text = _read(README)
    assert SYNC_COMMAND in text, (
        "README must document the generated-artifact sync command "
        f"{SYNC_COMMAND!r}"
    )
    assert "repositorio" in text.lower(), "the rebrand section is written in Spanish"
    for fact in (
        "JAI_CTX_",  # provider-neutral configuration family
        "read",  # the default mode
        "full",  # the opt-in mode
        "smart_search",
        "find_related",
    ):
        assert fact in text, f"README must still document {fact!r}"


def test_guide_exists_and_covers_capabilities_and_frozen_contract():
    """`docs/jai-context-retrieval.md` is the concise guide, in Spanish."""
    text = _read(GUIDE)
    assert DISPLAY_NAME in text, f"the guide must name {DISPLAY_NAME!r}"
    for capability in ("context_links", "provenance", "record_invalidations"):
        assert capability in text, f"the guide must cover {capability}()"
    for pin in ("smart_search", "find_related", "JAI_CTX_MODE", "JAI_CTX_"):
        assert pin in text, f"the guide must state the frozen contract: {pin!r}"
    assert "contrato" in text.lower(), "the guide states the frozen contract in Spanish"


def test_pi_readme_documents_switches_keys_and_sync():
    text = _read(PI_README)
    for mention in (
        "enableSmartSearch",
        "enableFindRelated",
        "jaiContextMode",
        "JAI_CTX_",
        "sync_installed_extension.py",
    ):
        assert mention in text, f"pi/jai-context-retrieval/README.md must document {mention!r}"


def test_tools_readme_documents_jai_ctx_keys_and_sync():
    text = _read(TOOLS_README)
    for mention in (
        "JAI_CTX_",
        "sync_installed_extension.py",
        "enableSmartSearch",
        "enableFindRelated",
    ):
        assert mention in text, f"tools/README.md must document {mention!r}"


def test_skill_description_mentions_the_display_name():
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


def test_distribution_name_is_renamed_and_the_import_paths_stay():
    """The distribution is `jai-context-retrieval`; both module names stay."""
    text = _read(PYPROJECT)
    assert re.search(r'^name\s*=\s*"jai-context-retrieval"$', text, re.MULTILINE), (
        "the distribution name is `jai-context-retrieval` after T1"
    )
    assert (REPO / "src" / "smart_retrieval.py").is_file(), (
        "the module file src/smart_retrieval.py is never renamed or moved"
    )
    assert (REPO / "src" / "jai_context_retrieval.py").is_file()
    modules = re.search(r"py-modules\s*=\s*\[(.*?)\]", text, re.DOTALL)
    assert modules, "pyproject must keep its py-modules list"
    names = re.findall(r'"([^"]+)"', modules.group(1))
    assert "smart_retrieval" in names and "jai_context_retrieval" in names, (
        "both module names must stay installable side by side"
    )


def test_old_addresses_are_gone():
    """T1 moved them: the old directories and files must not exist anymore.

    Scope note: these absence assertions read the working tree only. An
    installed host copy — or a stale pre-rename installed directory — is not
    visible from here, and this suite deliberately does not test live host
    state; keeping installed copies in sync is the responsibility of
    `tools/settings/sync_installed_extension.py` and `install.sh`.
    """
    assert not (REPO / "pi" / "smart-retrieval").exists(), (
        "the extension directory is pi/jai-context-retrieval now"
    )
    assert not (REPO / "tools" / "mcp" / "smart_retrieval_mcp.py").exists(), (
        "the MCP server file is tools/mcp/jai_context_retrieval_mcp.py now"
    )
    assert not (
        REPO / ".agents" / "skills" / "smart-retrieval-master"
    ).exists(), "the skill directory is jai-context-retrieval-master now"


def test_module_alias_is_importable_beside_the_original():
    """Both import paths answer, and neither replaces the other."""
    sys.path.insert(0, str(REPO / "src"))
    try:
        original = importlib.import_module("smart_retrieval")
        alias = importlib.import_module("jai_context_retrieval")
    finally:
        sys.path.remove(str(REPO / "src"))
    assert hasattr(original, "SmartRetrieval")
    assert hasattr(alias, "ContextRetrieval")


def test_tool_names_and_server_prefix_are_unchanged():
    """The two tool names and the registration key the host already loads.

    The registration key `smart_retrieval` is what produces the
    `mcp__smart_retrieval__` prefix; renaming it would break every host
    config that references the old prefix, so T1 keeps it: the registration
    key is part of the frozen contract the rename must not move.
    """
    server = _read(MCP_SERVER)
    published = re.findall(r'"name"\s*:\s*"(smart_search|find_related)"', server)
    assert set(published) == {"smart_search", "find_related"}, (
        f"the MCP server must publish exactly the two tool names, got {sorted(set(published))}"
    )
    index = _read(PI_INDEX)
    for tool in ("smart_search", "find_related"):
        assert f'name: "{tool}"' in index, f"the Pi extension must keep registering {tool!r}"
    assert 'pi.registerMcpServer("smart_retrieval"' in index, (
        "the MCP registration key stays `smart_retrieval`, which is what produces "
        "the mcp__smart_retrieval__ prefix"
    )

    registration = _read(TOOLS_README)
    assert '"smart_retrieval"' in registration, (
        "the MCP registration key stays `smart_retrieval`, which is what produces "
        "the mcp__smart_retrieval__ prefix"
    )
    assert "mcp__smart_retrieval__" in registration, (
        "the documented server prefix must stay mcp__smart_retrieval__"
    )


def test_extension_and_mcp_server_paths_are_the_new_ones():
    """The extension points at the renamed MCP server file."""
    index = _read(PI_INDEX)
    assert "jai_context_retrieval_mcp.py" in index, (
        "the extension must spawn tools/mcp/jai_context_retrieval_mcp.py"
    )
    assert MCP_SERVER.is_file(), "the renamed MCP server file must exist"


def test_skill_directory_and_name_are_renamed():
    """`tests/test_canonical_skills.py` pins the same pair."""
    assert SKILL.is_file(), "the skill directory is .agents/skills/jai-context-retrieval-master"
    fields = _frontmatter(_read(SKILL))
    assert fields.get("name") == "jai-context-retrieval-master", (
        f"the skill name must follow its directory, got {fields.get('name')!r}"
    )
    # The old habit still loads the skill: `smart-retrieval` stays a trigger
    # keyword in the description alongside the new name.
    assert "smart-retrieval" in fields.get("description", ""), (
        "the skill description must keep `smart-retrieval` as a trigger keyword"
    )


def test_settings_path_is_renamed_with_a_legacy_fallback():
    """The settings file is `jai-context-retrieval.json`, and the legacy file
    keeps working: the extension reads the new path first and falls back to
    `smart-retrieval.json` when the new one is absent, so an install that
    never migrated keeps its configuration — the rename deliberately leaves
    the tool names and the MCP registration key unchanged."""
    text = _read(PI_README)
    assert "~/.pi/agent/jai-context-retrieval.json" in text, (
        "the settings path is ~/.pi/agent/jai-context-retrieval.json"
    )
    assert "NAN_API_KEY" in text, "the legacy NAN_* alias must stay documented"
    index = _read(PI_INDEX)
    assert "jai-context-retrieval.json" in index, (
        "the extension must read ~/.pi/agent/jai-context-retrieval.json"
    )
    # The legacy fallback must be a live constant and a live branch, not a
    # stray mention in a comment. Match on the stable semantic parts — the
    # constant name and that it is assigned a path to the legacy filename —
    # rather than the exact source spelling, so a harmless reformat of the
    # declaration does not break this guard, while removing or repointing the
    # constant still does.
    legacy_decl = re.search(r"\bLEGACY_USER_SETTINGS\s*=\s*([^;]+)", index)
    assert legacy_decl, "the legacy constant LEGACY_USER_SETTINGS must be declared"
    legacy_value = legacy_decl.group(1)
    assert "smart-retrieval.json" in legacy_value, (
        "the legacy constant must point at the pre-rename settings file "
        "~/.pi/agent/smart-retrieval.json"
    )
    assert "path.join" in legacy_value or "AGENT_DIR" in legacy_value, (
        "the legacy constant must be built from the agent directory path"
    )
    assert "LEGACY_USER_SETTINGS" in _settings_path_body(index), (
        "settingsPath() must reference the legacy constant, so the fallback "
        "branch cannot be dead code"
    )


def test_settings_path_branch_order_is_pinned():
    """The settings precedence chain is pinned by branch position, not substring.

    `settingsPath()` resolves in exactly this order: an explicit
    `SMART_RETRIEVAL_SETTINGS` env override, then the new settings file, then
    the pre-rename file, then the bundled example. A future edit that drops,
    reorders, or duplicates a branch — or returns early before the env check —
    would silently change which settings file a migrated install reads. The
    test pins this three ways: each branch's first occurrence must be found and
    appear in order, no `return` may precede the env override, and each file
    branch must carry exactly one guard (no duplicated branch).
    """
    body = _settings_path_body(_read(PI_INDEX))
    branches = [
        ("env override", r"process\.env\.SMART_RETRIEVAL_SETTINGS"),
        ("new settings file", r"\bUSER_SETTINGS\b"),
        ("legacy pre-rename file", r"\bLEGACY_USER_SETTINGS\b"),
        ("bundled example", r"\bBUNDLED_SETTINGS\b"),
    ]
    positions = []
    for label, pattern in branches:
        match = re.search(pattern, body)
        assert match, f"settingsPath() must keep the {label} branch"
        positions.append(match.start())
    assert positions == sorted(positions), (
        "settingsPath() precedence must be env override -> new file -> legacy "
        "file -> bundled example, got "
        + ", ".join(f"{label} at {pos}" for (label, _), pos in zip(branches, positions))
    )
    # No early return before the env override: a return ahead of it would
    # change which settings file a host reads while the order check stayed
    # green.
    env_pos = re.search(r"process\.env\.SMART_RETRIEVAL_SETTINGS", body).start()
    assert "return" not in body[:env_pos], (
        "settingsPath() must not return before the env override check"
    )
    # The legacy branch must be a live branch, not a dead mention, and each
    # file branch must be a single guard: a duplicated existsSync/return for
    # the same file would mean a dead or reordered branch the position check
    # alone would not catch.
    assert body.count("existsSync(LEGACY_USER_SETTINGS)") == 1
    assert body.count("return LEGACY_USER_SETTINGS") == 1
    assert body.count("existsSync(USER_SETTINGS)") == 1
    assert body.count("return USER_SETTINGS") == 1
    assert body.count("return BUNDLED_SETTINGS") == 1
