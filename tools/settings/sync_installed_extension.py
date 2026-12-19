#!/usr/bin/env python3
"""Sync the repo source of truth into the installed host copies and the
user-level agent skills.

Spec: odd/tasks/jai-context-retrieval.md, T0 (S1, S5);
odd/tasks/installer-skills.md, I1 (S2).

It lives in `tools/settings/` with the rest of the settings surface because
`tools/` tracks no loose files: every tracked tool sits in a context directory
(`mcp/`, `settings/`, `e2e/`), which is what `tests/test_tools_layout.py` pins.
The path is therefore part of the contract: `tests/test_installed_extension_sync.py`
and any operator command name this file, never the old `tools/` location.

Two hosts load this extension from an installed copy that drifts from the
repository, so the tool a user already runs can be older than the code we ship:

    ~/.gentle-shell/agent/extensions/rhizoma   (Gentle Shell)
    ~/.pi/agent/extensions/rhizoma             (Pi)

This script compares or copies exactly the three files the extension loads and
documents from `pi/rhizoma/`:

    index.ts, settings.example.json, README.md

Everything else is out of bounds on purpose:

- `settings.json` in an installed copy is the live settings file a user edits;
  only `settings.example.json` is a source artifact. It is never read or
  written here.
- `scripts/` holds local material of the installed copy; it is never touched.
- An installed directory that does not exist is created by a sync (reported as
  `CREATED` on stderr, naming `install.sh` as the full migration route), so a
  host that still has only the pre-rename copy — or no copy at all — receives
  the renamed extension through the documented sync path and never runs a
  version the tree does not have. Under `--check` a missing directory is
  reported as `DRIFT` and nothing is created, so a machine that never
  installed a host stays clean until the operator syncs or runs `install.sh`.

The same tool carries the repository's agent skills: every directory under
`.agents/skills/` that holds a `SKILL.md` is compared or copied recursively
into the user-level Agent Skills directory

    ~/.agents/skills/<skill-name>/

where Pi and Gentle Shell load user skills (Pi docs/skills.md) — one shared
destination for both hosts; the extension host map above is unchanged by it.
The skills source is optional local material: `.agents/*` is git-ignored, so a
published clone has no `.agents/skills/` at all. An absent source directory is
zero skills — the extension half still syncs or checks, no skill files are
reported, nothing is created under `~/.agents/skills/`, and the exit code stays
0. A source path that exists but is not a directory is a real failure (exit 2).
Skills use the same file-level semantics: `OK` per in-sync or copied file,
`DRIFT` per differing or missing file and per missing destination skill
directory under `--check` (never created there), `CREATED` notes for
directories a sync creates. A directory without a `SKILL.md` is not a skill,
and junk entries named `__pycache__` or `.DS_Store` at any depth are never
copied. A sync copies and updates; it never deletes.

Output carries paths and status tokens only, never file content, and every token
has one documented stream. Status tokens go to stdout: `OK <path>` for a file
that already matches or was just copied, and `DRIFT <path>` for a file that
differs under `--check`, a missing installed directory under `--check`, or a
file or directory the sync could not create or copy. Notes go to stderr: a
`CREATED <path>` note marks a directory the sync just created, and a `note:`
line gives the migration route for a missing directory. No settings file and no
credential is ever read.

Usage:
    python3 tools/settings/sync_installed_extension.py           # copy, report OK
    python3 tools/settings/sync_installed_extension.py --check   # compare only

Exit codes:
    0   in sync (or, without --check, successfully synced); an absent
        `.agents/skills/` source counts as zero skills, never an error
    1   --check found drift; nothing was written
    2   a source file is missing, the skills source path exists but is not a
        directory, an installed directory could not be created, or a copy failed
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
SOURCE_DIR = REPO_ROOT / "pi" / "rhizoma"
SKILLS_SOURCE_DIR = REPO_ROOT / ".agents" / "skills"

# The exact surface the extension loads; nothing else is synced.
SOURCE_FILES = ("index.ts", "settings.example.json", "README.md")

# Host -> installed extension directory. Order only affects output. The
# skills surface deliberately does not extend this map: it has one shared
# user-level destination (`skills_root`), not per-host copies.
INSTALLED_RELATIVE = {
    "gentle-shell": Path(".gentle-shell/agent/extensions/rhizoma"),
    "pi": Path(".pi/agent/extensions/rhizoma"),
}

# Junk names that are never copied out of a skill source tree, at any depth.
SKILLS_JUNK = frozenset({"__pycache__", ".DS_Store"})

OK = "OK"
DRIFT = "DRIFT"


def installed_dirs(home: Path | None = None) -> tuple[Path, ...]:
    """Installed extension directories, resolved against `home`."""
    base = Path.home() if home is None else home
    return tuple(base / rel for rel in INSTALLED_RELATIVE.values())


def skills_root(home: Path | None = None) -> Path:
    """The user-level Agent Skills dir the installed skill copies live in.

    Pi and Gentle Shell load user skills from `<home>/.agents/skills/`
    (Pi docs/skills.md), so both hosts share this one destination.
    """
    base = Path.home() if home is None else home
    return base / ".agents" / "skills"


def discover_skills(source_dir: Path | None = None) -> tuple[Path, ...]:
    """Every skill in the source tree: a directory that holds a `SKILL.md`,
    sorted by name. A directory without a `SKILL.md` is not a skill. An absent
    source directory is zero skills — a published clone carries no local
    `.agents/skills/` material."""
    base = SKILLS_SOURCE_DIR if source_dir is None else source_dir
    if not base.is_dir():
        return ()
    return tuple(
        sorted(
            (p for p in base.iterdir() if p.is_dir() and (p / "SKILL.md").is_file()),
            key=lambda p: p.name,
        )
    )


def _skill_files(skill_dir: Path):
    """Every file of a skill tree, sorted, skipping junk names
    (`__pycache__`, `.DS_Store`) at any depth."""
    for path in sorted(skill_dir.rglob("*")):
        if any(part in SKILLS_JUNK for part in path.relative_to(skill_dir).parts):
            continue
        if path.is_file():
            yield path


def _note_created(path: Path) -> None:
    """The stderr note marking a directory a sync just created."""
    print(
        f"CREATED {path} — it was not installed; run install.sh "
        "for the full migration route",
        file=sys.stderr,
    )


def _matches(source: Path, target: Path) -> bool:
    """True only when `target` is a file with byte-identical content."""
    if not target.is_file():
        return False
    return source.read_bytes() == target.read_bytes()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="tools/settings/sync_installed_extension.py",
        description=(
            "Copy pi/rhizoma/{index.ts,settings.example.json,README.md} into "
            "the installed extension copies and .agents/skills/* into "
            "~/.agents/skills/; --check only compares."
        ),
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="compare only, write nothing, exit 1 on drift",
    )
    args = parser.parse_args(argv)

    missing = [SOURCE_DIR / name for name in SOURCE_FILES if not (SOURCE_DIR / name).is_file()]
    if missing:
        for source in missing:
            print(f"MISSING {source}", file=sys.stderr)
        return 2

    # The skills source is optional local material: an absent directory is
    # zero skills (a published clone has no `.agents/skills/`), never an error.
    # A path that exists but is not a directory is a real failure.
    skills_source_present = SKILLS_SOURCE_DIR.is_dir()
    if SKILLS_SOURCE_DIR.exists() and not skills_source_present:
        print(
            f"note: {SKILLS_SOURCE_DIR} exists but is not a directory",
            file=sys.stderr,
        )
        return 2

    drift = 0
    for installed in installed_dirs():
        if not installed.is_dir():
            if args.check:
                # Never create a directory under --check; report it as drift so
                # the operator sees the host is not running the repo version.
                print(f"{DRIFT} {installed}")
                print(
                    f"note: {installed} is not installed — run install.sh to "
                    "migrate this host, or the sync without --check to create "
                    "it",
                    file=sys.stderr,
                )
                # Drift unit: a missing installed directory is one drift for the
                # host as a whole (the entire host is not running the repo
                # version), counted once. A missing or stale file inside an
                # existing directory is a per-file drift, counted per file below.
                drift += 1
                continue
            try:
                installed.mkdir(parents=True, exist_ok=True)
            except OSError:
                # DRIFT is a status token and lives on stdout like every other
                # one; the failure reason stays out of the token stream.
                print(f"{DRIFT} {installed}")
                return 2
            _note_created(installed)
        for name in SOURCE_FILES:
            source = SOURCE_DIR / name
            target = installed / name
            if _matches(source, target):
                print(f"{OK} {target}")
                continue
            if args.check:
                print(f"{DRIFT} {target}")
                drift += 1
                continue
            try:
                shutil.copyfile(source, target)
            except OSError:
                print(f"{DRIFT} {target}")
                return 2
            print(f"{OK} {target}")

    skills_drift, failure = _sync_skills(args.check, skills_source_present)
    if failure is not None:
        return failure

    return 1 if (drift or skills_drift) else 0


def _sync_skills(check: bool, source_present: bool = True) -> tuple[int, int | None]:
    """Sync or check the user-level skill copies into `skills_root()`.

    An absent skills source directory (`source_present` False) is zero skills:
    no destination root is created and nothing is reported, so a published
    clone syncs its extension copies without inventing a skills surface.

    Returns `(drift, failure)`: `failure` is 2 when a directory could not be
    created or a copy failed (DRIFT already reported on stdout), else None.
    Settings files are never read or written; only skill trees are touched.
    """
    if not source_present:
        return 0, None
    root = skills_root()
    drift = 0
    if not check and not root.is_dir():
        try:
            root.mkdir(parents=True, exist_ok=True)
        except OSError:
            # DRIFT is a status token and lives on stdout like every other
            # one; the failure reason stays out of the token stream.
            print(f"{DRIFT} {root}")
            return drift, 2
        _note_created(root)
    for skill in discover_skills():
        target = root / skill.name
        if not target.is_dir():
            if check:
                # Never create a directory under --check; report it as drift
                # so the operator sees the host has no copy of this skill.
                print(f"{DRIFT} {target}")
                print(
                    f"note: {target} is not installed — run install.sh to "
                    "migrate this host, or the sync without --check to create "
                    "it",
                    file=sys.stderr,
                )
                drift += 1
                continue
            try:
                target.mkdir(parents=True, exist_ok=True)
            except OSError:
                print(f"{DRIFT} {target}")
                return drift, 2
            _note_created(target)
        for source in _skill_files(skill):
            dest = target / source.relative_to(skill)
            if _matches(source, dest):
                print(f"{OK} {dest}")
                continue
            if check:
                print(f"{DRIFT} {dest}")
                drift += 1
                continue
            try:
                _ensure_dirs(dest.parent, target)
                shutil.copyfile(source, dest)
            except OSError:
                print(f"{DRIFT} {dest}")
                return drift, 2
            print(f"{OK} {dest}")
    return drift, None


def _ensure_dirs(dest_parent: Path, skill_target: Path) -> None:
    """Create the missing ancestor directories of `dest_parent` below
    `skill_target`, reporting each created directory as CREATED."""
    missing = []
    parent = dest_parent
    while parent != skill_target and not parent.exists():
        missing.append(parent)
        parent = parent.parent
    for directory in reversed(missing):
        directory.mkdir(parents=True, exist_ok=True)
        _note_created(directory)


if __name__ == "__main__":
    sys.exit(main())
