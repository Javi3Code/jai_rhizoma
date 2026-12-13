"""Phase-1 rebrand surface: the display name changes, nothing else does.

Spec: ``odd/tasks/jai-context-retrieval.md``, task **T5** (S0, S1, S5).

T5 is a *display* rebrand. The user-visible name becomes **JAI Context
Retrieval**, and every address a caller or an installed host already uses stays
exactly as it is:

- the repository path and the distribution name (``smart-retrieval``),
- the import path ``smart_retrieval`` and the parallel module alias
  ``jai_context_retrieval``,
- the MCP/native tool names ``smart_search`` and ``find_related``,
- the MCP server registration key ``smart_retrieval`` and therefore the
  ``mcp__smart_retrieval__`` prefix,
- the skill directory and frontmatter name ``smart-retrieval-master``,
- the settings path and every environment variable name.

These tests pin both halves. The rebrand half fails on the pre-T5 tree (no
display name anywhere, no guide, no rebrand section); the contract half passes
on the pre-T5 tree and must keep passing, because a rename that moved any of
those addresses would break the tool that is running today (S5 outranks every
other spec). Pure file reading plus two imports of already-installed modules:
no network, no subprocess.
"""

import importlib
import re
import sys
import pathlib

REPO = pathlib.Path(__file__).resolve().parent.parent
README = REPO / "README.md"
GUIDE = REPO / "docs" / "jai-context-retrieval.md"
PI_README = REPO / "pi" / "smart-retrieval" / "README.md"
TOOLS_README = REPO / "tools" / "README.md"
SKILL = REPO / ".agents" / "skills" / "smart-retrieval-master" / "SKILL.md"
PYPROJECT = REPO / "pyproject.toml"
MCP_SERVER = REPO / "tools" / "mcp" / "smart_retrieval_mcp.py"
PI_INDEX = REPO / "pi" / "smart-retrieval" / "index.ts"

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


# --- the rebrand half: the display name is present where the user reads it ---


def test_readme_title_is_the_display_name():
    """The README the repository ships opens with the new display name."""
    title = _read(README).splitlines()[0]
    assert title.startswith("# "), f"README must open with an H1, got {title!r}"
    assert DISPLAY_NAME in title, f"README H1 must name {DISPLAY_NAME!r}, got {title!r}"


def test_readme_explains_the_single_source_of_truth_section():
    """One short Spanish section carries the phase-1 facts, and only facts."""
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
        assert mention in text, f"pi/smart-retrieval/README.md must document {mention!r}"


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
        "the skill description must mention the display name; only the description "
        "changes, never the pinned name"
    )


def test_pyproject_description_mentions_the_display_name():
    text = _read(PYPROJECT)
    description = re.search(r'^description\s*=\s*"([^"]*)"', text, re.MULTILINE)
    assert description, "pyproject must declare a description"
    assert DISPLAY_NAME in description.group(1), (
        f"pyproject description must name {DISPLAY_NAME!r}, got {description.group(1)!r}"
    )


# --- the contract half: no address moved ---


def test_distribution_and_repository_names_are_unchanged():
    """Phase 1 renames nothing: no package rename, no shim, no move."""
    text = _read(PYPROJECT)
    assert re.search(r'^name\s*=\s*"smart-retrieval"$', text, re.MULTILINE), (
        "the distribution name stays `smart-retrieval` in phase 1"
    )
    assert (REPO / "src" / "smart_retrieval.py").is_file()
    assert (REPO / "src" / "jai_context_retrieval.py").is_file()
    modules = re.search(r"py-modules\s*=\s*\[(.*?)\]", text, re.DOTALL)
    assert modules, "pyproject must keep its py-modules list"
    names = re.findall(r'"([^"]+)"', modules.group(1))
    assert "smart_retrieval" in names and "jai_context_retrieval" in names, (
        "both module names must stay installable side by side"
    )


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
    """The two tool names and the registration key the host already loads."""
    server = _read(MCP_SERVER)
    published = re.findall(r'"name"\s*:\s*"(smart_search|find_related)"', server)
    assert set(published) == {"smart_search", "find_related"}, (
        f"the MCP server must publish exactly the two tool names, got {sorted(set(published))}"
    )
    index = _read(PI_INDEX)
    for tool in ("smart_search", "find_related"):
        assert f'name: "{tool}"' in index, f"the Pi extension must keep registering {tool!r}"

    registration = _read(TOOLS_README)
    assert '"smart_retrieval"' in registration, (
        "the MCP registration key stays `smart_retrieval`, which is what produces "
        "the mcp__smart_retrieval__ prefix"
    )
    assert "mcp__smart_retrieval__" in registration, (
        "the documented server prefix must stay mcp__smart_retrieval__"
    )


def test_skill_directory_and_name_are_unchanged():
    """`tests/test_canonical_skills.py` pins the same pair; T5 must not move it."""
    assert SKILL.is_file(), "the skill directory stays .agents/skills/smart-retrieval-master"
    fields = _frontmatter(_read(SKILL))
    assert fields.get("name") == "smart-retrieval-master", (
        f"the skill name must stay pinned, got {fields.get('name')!r}"
    )


def test_settings_path_and_env_names_are_unchanged():
    """The settings file path and the legacy variable family are untouched."""
    text = _read(PI_README)
    assert "~/.pi/agent/smart-retrieval.json" in text, (
        "the settings path stays ~/.pi/agent/smart-retrieval.json"
    )
    assert "NAN_API_KEY" in text, "the legacy NAN_* alias must stay documented"
