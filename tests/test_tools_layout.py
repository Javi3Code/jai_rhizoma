#!/usr/bin/env python3
"""Pin the tools/ layout contract: context directories, telemetry local-only.

Spec: odd/tasks/tools-by-context.md, T2 (S3, S4, S5).

tools/ is split one directory per context — mcp/, settings/, e2e/ are tracked,
telemetry/ is local material: git-ignored, present on disk, never committed.
The installer contract is the reason this file exists: install.sh may never
require a path that is not git-tracked, or a clean clone cannot install
(S5). These tests would have caught the earlier attempt to unversion all of
tools/ outright.
"""

import re
import shutil
import subprocess
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
INSTALL_SH = REPO_ROOT / "install.sh"
TRACKED_CONTEXTS = ("mcp", "settings", "e2e")


def git(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(["git", *args], cwd=REPO_ROOT, capture_output=True, text=True)


def require_git() -> None:
    if shutil.which("git") is None:
        pytest.skip("git is not available on PATH")
    if git("rev-parse", "--git-dir").returncode != 0:
        pytest.skip("not inside a git repository")


def is_tracked(rel_path: str) -> bool:
    return git("ls-files", "--error-unmatch", "--", rel_path).returncode == 0


def tools_path_tokens(script_text: str):
    """Every repository path install.sh mentions under tools/, deduped."""
    return sorted(set(re.findall(r"tools/[\w./-]+\.py", script_text)))


def test_install_required_tools_paths_are_git_tracked():
    """install.sh's required-path check must only name tracked material (S5)."""
    require_git()
    text = INSTALL_SH.read_text(encoding="utf-8")
    match = re.search(r"for required in ([^;]+); do", text)
    assert match, "install.sh no longer declares its required-path list"
    required = match.group(1).split()
    assert required, "install.sh required-path list is empty"
    for rel in required:
        if not rel.startswith("tools/"):
            continue
        assert is_tracked(rel), (
            f"install.sh requires {rel}, which is not git-tracked: "
            "a clean clone would fail the installer"
        )


def test_every_tools_reference_in_install_sh_is_tracked_and_present():
    """Each tools/ path install.sh invokes must be tracked and on disk."""
    require_git()
    text = INSTALL_SH.read_text(encoding="utf-8")
    refs = tools_path_tokens(text)
    assert refs, "install.sh mentions no tools/ paths at all"
    for rel in refs:
        assert is_tracked(rel), f"install.sh references untracked {rel}"
        assert (REPO_ROOT / rel).is_file(), f"install.sh references missing {rel}"


def test_tracked_tools_files_live_only_in_context_directories():
    """No loose files under tools/: every tracked file sits in a context."""
    require_git()
    tracked = git("ls-files", "--", "tools").stdout.splitlines()
    assert tracked, "no tracked files under tools/ at all — tools/ was unversioned?"
    for rel in tracked:
        parts = Path(rel).parts  # ('tools', <rest>...)
        assert parts[0] == "tools"
        if len(parts) == 1 or parts[1] == "README.md":
            continue  # tools/README.md documents the layout itself
        assert parts[1] in TRACKED_CONTEXTS, (
            f"{rel} is tracked but sits outside the context directories "
            f"({', '.join(TRACKED_CONTEXTS)})"
        )


def test_telemetry_context_is_local_only():
    """tools/telemetry/ stays git-ignored and never tracked — unconditionally.

    The on-disk half (the two local files existing) only holds on a machine
    that carries the local material; on a clean clone it is absent by design
    (S5: a clean clone must still install and pass its suite), so that half
    skips instead of failing. The ignore/tracked invariants hold on any clone.
    Nothing here imports or execs the telemetry CLI.
    """
    require_git()
    names = ("telemetry_tool.py", "test_telemetry_tool.py")
    # Unconditional half: never tracked, always ignored — true with or without
    # the local material on disk (check-ignore evaluates patterns, not files).
    for name in names:
        rel = f"tools/telemetry/{name}"
        assert not is_tracked(rel), f"{rel} must not be git-tracked"
        result = git("check-ignore", "-v", "--", rel)
        assert result.returncode == 0, f"{rel} is not git-ignored"
        assert "/tools/telemetry/" in result.stdout
    # On-disk half: local material present only on this machine.
    if not (REPO_ROOT / "tools" / "telemetry").is_dir():
        pytest.skip(
            "tools/telemetry/ is not on disk (clean clone: the local material "
            "is absent by design, S5); the ignore/tracked invariants above "
            "were still verified"
        )
    for name in names:
        rel = f"tools/telemetry/{name}"
        assert (REPO_ROOT / rel).is_file(), f"{rel} must stay on disk as local material"


def test_install_sh_is_bash_syntax_valid():
    """install.sh must pass `bash -n`.

    The path-tracked assertions only prove the referenced paths exist; they
    cannot catch a broken script. Skips cleanly when bash is unavailable.
    """
    bash = shutil.which("bash")
    if bash is None:
        pytest.skip("bash is not available on PATH")
    result = subprocess.run(
        [bash, "-n", str(INSTALL_SH)], capture_output=True, text=True
    )
    assert result.returncode == 0, f"bash -n install.sh failed:\n{result.stderr}"


def test_gitignore_declares_the_telemetry_context():
    require_git()
    lines = (REPO_ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()
    assert "/tools/telemetry/" in lines, (
        ".gitignore must ignore exactly the telemetry context, not tools/"
    )