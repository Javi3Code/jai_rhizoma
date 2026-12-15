#!/usr/bin/env python3
"""Sync the repo extension source of truth into the installed host copies.

Spec: odd/tasks/jai-context-retrieval.md, T0 (S1, S5).

It lives in `tools/settings/` with the rest of the settings surface because
`tools/` tracks no loose files: every tracked tool sits in a context directory
(`mcp/`, `settings/`, `e2e/`), which is what `tests/test_tools_layout.py` pins.
The path is therefore part of the contract: `tests/test_installed_extension_sync.py`
and any operator command name this file, never the old `tools/` location.

Two hosts load this extension from an installed copy that drifts from the
repository, so the tool a user already runs can be older than the code we ship:

    ~/.gentle-shell/agent/extensions/jai-context-retrieval   (Gentle Shell)
    ~/.pi/agent/extensions/jai-context-retrieval             (Pi)

This script compares or copies exactly the three files the extension loads and
documents from `pi/jai-context-retrieval/`:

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
    0   in sync (or, without --check, successfully synced)
    1   --check found drift; nothing was written
    2   a source file is missing, an installed directory could not be created,
        or a copy failed
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
SOURCE_DIR = REPO_ROOT / "pi" / "jai-context-retrieval"

# The exact surface the extension loads; nothing else is synced.
SOURCE_FILES = ("index.ts", "settings.example.json", "README.md")

# Host -> installed extension directory. Order only affects output.
INSTALLED_RELATIVE = {
    "gentle-shell": Path(".gentle-shell/agent/extensions/jai-context-retrieval"),
    "pi": Path(".pi/agent/extensions/jai-context-retrieval"),
}

OK = "OK"
DRIFT = "DRIFT"


def installed_dirs(home: Path | None = None) -> tuple[Path, ...]:
    """Installed extension directories, resolved against `home`."""
    base = Path.home() if home is None else home
    return tuple(base / rel for rel in INSTALLED_RELATIVE.values())


def _matches(source: Path, target: Path) -> bool:
    """True only when `target` is a file with byte-identical content."""
    if not target.is_file():
        return False
    return source.read_bytes() == target.read_bytes()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="tools/settings/sync_installed_extension.py",
        description=(
            "Copy pi/jai-context-retrieval/{index.ts,settings.example.json,README.md} "
            "into the installed extension copies; --check only compares."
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
            print(
                f"CREATED {installed} — it was not installed; run install.sh "
                "for the full migration route",
                file=sys.stderr,
            )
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

    return 1 if drift else 0


if __name__ == "__main__":
    sys.exit(main())
