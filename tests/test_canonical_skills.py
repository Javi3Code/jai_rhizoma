"""
Guard for the agent skills committed in this repository: `.agents/skills/` is the
single home of every skill, tracked in Git like any other source directory. No
installer step copies them anywhere, so whatever is committed here is exactly what
the agent loads.

The tests exercise the versioned tree only, plus one read-only `git check-ignore`
assertion proving the skills subtree is not silently ignored again. Pure file
reading and read-only Git queries; no network.
"""

import pathlib
import re
import shutil
import subprocess

import pytest

REPO = pathlib.Path(__file__).resolve().parent.parent
SKILLS_DIR = REPO / ".agents" / "skills"

# The committed set of skills. A skill may only leave this list by an explicit
# change here, so a silently dropped skill fails the suite.
EXPECTED_SKILLS = {"jai-context-retrieval-master", "telemetry-review"}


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
    assert SKILLS_DIR.is_dir(), f"{SKILLS_DIR} must exist and hold the committed skills"
    on_disk = {p.parent.name for p in SKILLS_DIR.glob("*/SKILL.md")}
    assert on_disk == EXPECTED_SKILLS, (
        f"committed skills {sorted(on_disk)} != expected {sorted(EXPECTED_SKILLS)}"
    )


def test_every_canonical_skill_has_a_valid_frontmatter():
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


def test_committed_skills_are_not_git_ignored():
    """The `.agents/` ignore rule must never swallow a committed skill path.

    Directly observable fact: `git check-ignore --no-index <path>` exits
    non-zero when the path is NOT ignored and 0 when it IS. `--no-index` is
    load-bearing: git skips tracked paths by default, so without it the
    ignore rules are never exercised and this guard passes vacuously. Skipped
    cleanly when Git is unavailable or the tree is not a repository.
    """
    if shutil.which("git") is None:
        pytest.skip("git is not installed")
    try:
        inside = subprocess.run(
            ["git", "rev-parse", "--is-inside-work-tree"],
            cwd=REPO, capture_output=True, text=True,
        )
    except OSError as exc:  # pragma: no cover - only on a broken Git install
        pytest.skip(f"git could not run: {exc}")
    if inside.returncode != 0 or inside.stdout.strip() != "true":
        pytest.skip("not a Git work tree")

    for name in sorted(EXPECTED_SKILLS):
        rel = f".agents/skills/{name}/SKILL.md"
        result = subprocess.run(
            ["git", "check-ignore", "--no-index", "--", rel],
            cwd=REPO, capture_output=True, text=True,
        )
        # Non-zero exit = not ignored. Exit 0 = Git would ignore the path
        # (the `!` negation rules re-include it, so a healthy tree exits 1).
        if result.returncode != 0:
            continue
        # Only on failure: fetch the matching rule for the message. `-v`
        # prints `<source>:<line>:<rule>\t<path>`; with `--no-index` a plain
        # (non-`!`) rule here means the skills subtree became git-ignored.
        detail = subprocess.run(
            ["git", "check-ignore", "-v", "--no-index", "--", rel],
            cwd=REPO, capture_output=True, text=True,
        )
        assert False, (
            f"{rel} is ignored by Git (matching rule: {detail.stdout.strip()!r}); "
            "the skills subtree must stay versioned — the `!.agents/skills/` "
            "negation rules in .gitignore must keep committing every skill"
        )


if __name__ == "__main__":
    pytest.main([__file__])
