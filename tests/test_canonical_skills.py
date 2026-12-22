"""
Guard for the agent skills in this repository: `.agents/skills/` is the single
home of every skill on the working tree. By owner decision the whole `.agents/`
tree is git-ignored — the skills are not versioned — but the agent still loads
them from disk, so the guards below check the on-disk tree only.

The skills are local-only material: a published clone has no `.agents/skills/`
at all, and there the local-skill pins skip with a reason instead of failing.
When the directory is present, every pin below applies unchanged.

Pure file reading; no network.
"""

import pathlib
import re

import pytest

REPO = pathlib.Path(__file__).resolve().parent.parent
SKILLS_DIR = REPO / ".agents" / "skills"

# The committed set of skills. A skill may only leave this list by an explicit
# change here, so a silently dropped skill fails the suite.
EXPECTED_SKILLS = {"rhizoma-master", "telemetry-review", "memory-standard-migration"}


def _require_local_skills():
    """The local-skill pins apply to the working tree only: `.agents/` is
    git-ignored, so a published clone carries no skills to pin."""
    if not SKILLS_DIR.is_dir():
        pytest.skip(
            f"{SKILLS_DIR} is local-only material (git-ignored) and absent in "
            "a published clone; the local-skill pins apply to the working tree"
        )


def _frontmatter(skill_md: str) -> dict:
    """Parse the leading --- delimited YAML block. No yaml dep: the contract
    only needs two simple top-level scalar/multiline-quoted fields."""
    assert skill_md.startswith("---\n"), "SKILL.md must open with a frontmatter block"
    end = skill_md.find("\n---\n", 4)
    assert end != -1, "SKILL.md frontmatter block must be closed by a --- line"
    block = skill_md[4:end]
    fields = {}
    # Top-level lines only: a field starts at a non-space/non-tab character, so
    # nested mappings (e.g. `metadata:` with indented children) do not match.
    for line in block.splitlines():
        if not line or line[0] in " \t\n#":
            continue
        match = re.match(r"([\w-]+):\s*(.+)$", line)
        if match:
            fields.setdefault(match.group(1), match.group(2).strip())
    return fields


def test_committed_skills_are_exactly_the_expected_set():
    """Both skills must be committed in `.agents/skills/` — none missing, none extra."""
    _require_local_skills()
    assert SKILLS_DIR.is_dir(), f"{SKILLS_DIR} must exist and hold the committed skills"
    on_disk = {p.parent.name for p in SKILLS_DIR.glob("*/SKILL.md")}
    assert on_disk == EXPECTED_SKILLS, (
        f"committed skills {sorted(on_disk)} != expected {sorted(EXPECTED_SKILLS)}"
    )


def test_every_canonical_skill_has_a_valid_frontmatter():
    _require_local_skills()
    skill_files = sorted(SKILLS_DIR.glob("*/SKILL.md"))
    assert skill_files, "the repository must ship at least one committed skill"
    for skill_md in skill_files:
        text = skill_md.read_text(encoding="utf-8")
        fields = _frontmatter(text)
        name = fields.get("name", "").strip().strip('"')
        description = fields.get("description", "").strip().strip('"')
        assert name, f"{skill_md}: frontmatter 'name' is missing or empty"
        assert description, f"{skill_md}: frontmatter 'description' is missing or empty"
        assert name == skill_md.parent.name, (
            f"{skill_md}: frontmatter name {name!r} does not match its directory"
        )


def test_every_referenced_doc_exists_in_the_committed_tree():
    """Each references/*.md named by a SKILL.md must exist beside it, and every
    file in references/ must be mentioned — the committed tree is what ships."""
    _require_local_skills()
    for skill_md in sorted(SKILLS_DIR.glob("*/SKILL.md")):
        text = skill_md.read_text(encoding="utf-8")
        mentioned = re.findall(r"references/[\w./-]+\.md", text)
        files_on_disk = {
            str(p.relative_to(skill_md.parent)) for p in skill_md.parent.glob("references/*.md")
        }
        if mentioned:
            for rel in mentioned:
                assert (skill_md.parent / rel).is_file(), (
                    f"{skill_md}: referenced {rel} does not exist in the committed tree"
                )
        dangling = files_on_disk - set(mentioned)
        assert not dangling, (
            f"{skill_md}: files in references/ never mentioned by the skill: {sorted(dangling)}"
        )


if __name__ == "__main__":
    pytest.main([__file__])
